"""Everything after LSTM training: baselines, campaigns, scores. Writes results/*.csv."""
import itertools

import lightgbm as lgb
import numpy as np
import pandas as pd

from one_month_gauge import config as C
from one_month_gauge import correct, data, gr4j, score

N_SETS = 1024          # GR4J parameter sets tried per catchment
TOP = 10               # ... of which the best few are averaged
SEEDS = (1, 2, 3)


def assemble(r, names):
    out = np.full(r.q.shape, np.nan, np.float32)
    for n in names:
        f = np.load(C.ART / f"{n}.npz")
        out[f["target"]] = f["pred"]
    return out


def lstm_predictions(r):
    main = np.mean([assemble(r, [f"out{k}s{s}" for k in range(C.N_FOLDS)]) for s in SEEDS], 0)
    gauged = np.mean([assemble(r, [f"gaugeds{s}"]) for s in SEEDS], 0)
    # pair[k][b] = prediction for catchment b by the model that saw neither b's fold nor fold k
    pair = np.full((C.N_FOLDS, *r.q.shape), np.nan, np.float32)
    for j, k in itertools.combinations(range(C.N_FOLDS), 2):
        f = np.load(C.ART / f"pair{j}{k}.npz")
        for b, p in zip(f["target"], f["pred"]):
            pair[k if r.fold[b] == j else j, b] = p
    return main, gauged, pair


# ---------------------------------------------------------------- baselines without a gauge
def seasonal(r, tr):
    doy = np.minimum(r.dates.dayofyear.to_numpy(), 365)
    out = np.empty_like(r.q)
    for k in range(C.N_FOLDS):
        d = r.fold != k
        c = np.array([np.nanmean(r.q[d][:, tr & (doy == j)]) for j in range(1, 366)])
        c = np.convolve(np.r_[c[-15:], c, c[:15]], np.ones(31) / 31, "valid")
        out[~d] = c[doy - 1]
    return out


def nearest(r):
    m = r.meta.loc[r.ids]
    la, lo = np.radians(m.ghi_lat.to_numpy()), np.radians(m.ghi_lon.to_numpy())
    h = np.sin((la[:, None] - la) / 2) ** 2 + np.cos(la[:, None]) * np.cos(la) * np.sin((lo[:, None] - lo) / 2) ** 2
    out = np.full_like(r.q, np.nan)
    for b in range(len(r.ids)):
        for d in np.argsort(h[b]):
            if r.system[d] != r.system[b]:
                gap = np.isnan(out[b])
                out[b, gap] = r.q[d, gap]
                if not np.isnan(out[b]).any():
                    break
    return out


def lgbm_features(x, static):
    p, cs = x[..., 0], np.cumsum(np.pad(x[..., 0], ((0, 0), (1, 0))), 1)
    f = [x[..., 0]]
    f += [np.pad(p, ((0, 0), (k, 0)))[:, : p.shape[1]] for k in (1, 2, 3)]
    for w in (3, 7, 15, 30, 90, 180, 270):
        i = np.arange(p.shape[1])
        f.append(cs[:, i + 1] - cs[:, np.maximum(i + 1 - w, 0)])
    f += [x[..., j] for j in range(1, x.shape[2])]
    f += [np.repeat(static[:, [j]], p.shape[1], 1) for j in range(static.shape[1])]
    return np.stack(f, -1).astype(np.float32)


def fit_lightgbm(r, F, tr, donors):
    sd = np.nanstd(np.where(tr, r.q, np.nan), 1) + 0.1
    d = donors[np.isfinite(sd[donors])]
    ok = np.isfinite(r.q[d]) & tr
    ok &= np.random.default_rng(0).random(ok.shape) < 0.4  # neighbouring days repeat each other
    w = np.repeat(1 / sd[d, None] ** 2, r.q.shape[1], 1)[ok]
    g = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=63, min_child_samples=200, subsample=0.7,
                          subsample_freq=1, colsample_bytree=0.6, n_jobs=1, verbose=-1, random_state=0)
    return g.fit(F[d][ok], r.q[d][ok], sample_weight=w)


def lightgbm_predictions(r, tr):
    """[catchment, day] from the model without that catchment's fold."""
    f = C.ART / "lightgbm.npy"
    if not f.exists():
        F, out = lgbm_features(r.x, r.static), np.empty_like(r.q)
        for k in range(C.N_FOLDS):
            g = fit_lightgbm(r, F, tr, np.flatnonzero(r.fold != k))
            for b in np.flatnonzero(r.fold == k):
                out[b] = np.maximum(g.predict(F[b]), 0)
        np.save(f, out)
    return np.load(f)


def lightgbm_pairs(r, tr):
    """[k, catchment, day] from the model that saw neither fold k nor the catchment's own fold."""
    f = C.ART / "lightgbm_pairs.npy"
    if not f.exists():
        F, out = lgbm_features(r.x, r.static), np.full((C.N_FOLDS, *r.q.shape), np.nan, np.float32)
        for j, k in itertools.combinations(range(C.N_FOLDS), 2):
            g = fit_lightgbm(r, F, tr, np.flatnonzero(~np.isin(r.fold, (j, k))))
            for b in np.flatnonzero(np.isin(r.fold, (j, k))):
                out[k if r.fold[b] == j else j, b] = np.maximum(g.predict(F[b]), 0)
        np.save(f, out)
    return np.load(f)


# ---------------------------------------------------------------- GR4J, simulated once per parameter set
class GR4J:
    """Simulations are kept from June 2004 on; fits to the training years are done on the way."""

    def __init__(self, r, tr):
        self.P = gr4j.parameter_sets(N_SETS)
        self.r = r
        self.off = int(np.flatnonzero(r.days(C.CAMPAIGN))[0])
        n, late = len(r.ids), r.q.shape[1] - self.off
        self.sims = np.empty((n, N_SETS, late), np.float16)
        self.full = np.full((n, N_SETS), np.nan)
        for b in range(n):
            s = gr4j.simulate_many(r.x[b, :, 0].astype(float), r.x[b, :, 6].astype(float), self.P)
            t = np.flatnonzero(tr & np.isfinite(r.q[b]))
            if len(t) > 365:
                self.full[b] = self.errors(s[:, t], r.q[b, t])
            self.sims[b] = s[:, self.off :]

    @staticmethod
    def errors(sim, obs):
        """Squared error of square-root flow for each parameter set."""
        o = np.sqrt(obs.astype(np.float32))
        return ((np.sqrt(sim.astype(np.float32)) - o) ** 2).mean(1) / (o.var() + 1e-3)

    def average(self, b, err):
        out = np.full(self.r.q.shape[1], np.nan, np.float32)
        if np.isfinite(err).all():
            out[self.off :] = self.sims[b][np.argsort(err)[:TOP]].astype(np.float32).mean(0)
        return out

    def regional(self):
        err = [np.nanmedian(self.full[self.r.fold != k], 0) for k in range(C.N_FOLDS)]
        return np.stack([self.average(b, err[k]) for b, k in enumerate(self.r.fold)])

    def local(self, b, t):
        t = t[np.isfinite(self.r.q[b, t])]
        return self.average(b, self.errors(self.sims[b][:, t - self.off], self.r.q[b, t]))


# ---------------------------------------------------------------- campaigns
def campaign_days(r, year, month, plan):
    """Day numbers measured. plan: ('run', n) in a row, or ('visits', n) spread over June to September."""
    if plan[0] == "run":
        s = r.dates.get_loc(pd.Timestamp(year if month >= 6 else year + 1, month, 1))
        return np.arange(s, s + plan[1])
    s = r.dates.get_loc(pd.Timestamp(year, 6, 15))
    return s + np.round(np.linspace(0, 107, plan[1])).astype(int)


PLANS = [(("run", 30), m) for m in range(1, 13)]
PLANS += [(("run", n), m) for n in (5, 10, 60, 90) for m in (8, 2)]
PLANS += [(("run", 365), 6), (("visits", 5), 6), (("visits", 10), 6), (("visits", 30), 6)]
YEARS = (2004, 2005, 2006)


def main():
    C.RES.mkdir(exist_ok=True)
    r = data.load()
    tr, te = r.days(C.TRAIN), r.days(C.TEST)
    use = np.isfinite(r.q[:, te]).sum(1) >= 1095
    print("catchments scored:", use.sum(), "of", len(use), flush=True)

    main_p, gauged, pair = lstm_predictions(r)
    logs = [np.load(C.ART / f"pair{j}{k}.npz")["log"] for j, k in itertools.combinations(range(5), 2)]
    pd.DataFrame(np.mean(logs, 0), columns=["epochs", "median_kge_on_left_out_donors"]).to_csv(C.RES / "epochs.csv", index=False, float_format="%.4f")

    print("baselines ...", flush=True)
    G = GR4J(r, tr)
    zero = {
        "Seasonal average": seasonal(r, tr),
        "Nearest gauge": nearest(r),
        "GR4J, regional": G.regional(),
        "LightGBM": lightgbm_predictions(r, tr),
        "LSTM": main_p,
        "LSTM trained on this river's 1981-2004 record": gauged,
    }
    zero["GR4J fitted to this river's 1981-2004 record"] = np.stack([G.average(b, G.full[b]) for b in range(len(r.ids))])
    zero["Average of LSTM, LightGBM and GR4J"] = (zero["LSTM"] + zero["LightGBM"] + zero["GR4J, regional"]) / 3
    rows = []
    for name, p in zero.items():
        for m, f in (("kge", score.kge), ("nse", score.nse), ("volume_error", score.volume_error)):
            rows.append(pd.DataFrame({"catchment": r.ids[use], "system": r.system[use], "model": name, "score": m,
                                      "value": score.each(f, r.q[use], p[use], te)}))
    pd.concat(rows).to_csv(C.RES / "ungauged_scores.csv", index=False, float_format="%.4f")

    print("campaigns ...", flush=True)
    F = correct.features(main_p)
    priors = []
    for k in range(C.N_FOLDS):
        d = r.fold != k
        priors.append(correct.fit_prior(pair[k][d], r.q[d], tr))
        print("prior", k, priors[-1], flush=True)
    base = {}
    for b in np.flatnonzero(use):
        w0 = correct.apply(priors[r.fold[b]], F[b], priors[r.fold[b]].mean)
        base[b] = {"lstm": main_p[b], "prior": w0}
    out = []

    def add(b, plan, month, year, method, sim, n):
        o = r.q[b, te]
        out.append((r.ids[b], r.system[b], plan[0], plan[1], month, year, method, n,
                    score.kge(o, sim[te]), score.nse(o, sim[te]), score.volume_error(o, sim[te])))

    for b in np.flatnonzero(use):
        add(b, ("none", 0), 0, 0, "No measurements", main_p[b], 0)
        add(b, ("none", 0), 0, 0, "Donor-average correction", base[b]["prior"], 0)
        pr = priors[r.fold[b]]
        for (plan, month), year in itertools.product(PLANS, YEARS):
            t = campaign_days(r, year, month, plan)
            ok = np.isfinite(r.q[b, t])
            if ok.mean() < 0.9:
                continue
            w, _ = correct.update(pr, F[b], r.q[b], t)
            add(b, plan, month, year, "Bayesian correction", correct.apply(pr, F[b], w), ok.sum())
            add(b, plan, month, year, "Ratio", main_p[b] * correct.ratio(main_p[b], r.q[b], t), ok.sum())
            add(b, plan, month, year, "GR4J, local", G.local(b, t), ok.sum())
    pd.DataFrame(out, columns=["catchment", "system", "plan", "days", "month", "year", "method", "n_obs", "kge", "nse", "volume_error"]).to_csv(
        C.RES / "campaign_scores.csv", index=False, float_format="%.4f")
    print("done")


if __name__ == "__main__":
    main()
