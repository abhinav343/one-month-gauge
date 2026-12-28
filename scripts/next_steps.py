"""Flood peaks, and visit days chosen during the season (docs/design-next-steps.md). Needs learn_trust.py to have run."""
import itertools

import numpy as np
import pandas as pd

from evaluate import N_SETS, TOP, YEARS, GR4J, campaign_days, lightgbm_pairs, lightgbm_predictions, lstm_predictions
from learn_trust import DONOR_YEARS, local_sim
from one_month_gauge import config as C
from one_month_gauge import correct, data, gr4j, peaks, score, trust

RULES = ("Trusted GR4J blend", "Trusted ratio")


def main():
    r = data.load()
    tr = r.days(C.TRAIN)
    te = np.flatnonzero(r.days(C.TEST))
    lstm_out, gauged, lstm_pair = lstm_predictions(r)
    lgb_out, lgb_pair = lightgbm_predictions(r, tr), lightgbm_pairs(r, tr)
    P = gr4j.parameter_sets(N_SETS)
    simulate = lambda b: gr4j.simulate_many(r.x[b, :, 0].astype(float), r.x[b, :, 6].astype(float), P)
    use = np.isfinite(r.q[:, te]).sum(1) >= 1095
    n, folds = len(r.ids), range(C.N_FOLDS)
    water_year = np.where(r.dates.month >= 6, r.dates.year, r.dates.year - 1)[te]
    tv = pd.read_csv(C.RES / "trust_values.csv").query("base == 'Average' and method == 'Trusted GR4J blend'")
    believed = {(row.plan, row.days, row.month, row.fold): row.trust for row in tv.itertuples()}

    full = np.full((n, N_SETS), np.nan)
    for b in range(n):
        t = np.flatnonzero(tr & np.isfinite(r.q[b]))
        if len(t) > 365:
            full[b] = GR4J.errors(simulate(b)[:, t], r.q[b, t])
    best = {(j, k): np.argsort(np.nanmedian(full[~np.isin(r.fold, (j, k))], 0))[:TOP] for j in folds for k in folds}

    def visits(p, year, kind):
        if kind == "fixed":
            return campaign_days(r, year, 6, ("visits", 5))
        first = r.dates.get_loc(pd.Timestamp(year, 6, 15))
        return peaks.responsive_visits(p, first, first + 107, np.quantile(p[tr], 0.9))

    def families(b, p, sims, year, days):
        """KGE for every trust value, for both kinds of visit; None unless all visits of both kinds were measured."""
        out = []
        for kind in ("fixed", "responsive"):
            t = visits(p, year, kind)
            if not np.isfinite(r.q[b, t]).all():
                return None
            loc = local_sim(sims, r.q[b], t)[days]
            fam = [trust.blend_family(p[days], loc), trust.ratio_family(p[days], correct.ratio(p, r.q[b], t))]
            out.append([trust.kge_many(r.q[b, days], f) for f in fam])
        return np.array(out)  # [kind, rule, trust]

    flood, donor, target = [], [], []
    for b in range(n):
        sims, own = simulate(b), r.fold[b]
        for k in folds:
            if k == own:
                continue
            p = (lstm_pair[k, b] + lgb_pair[k, b] + sims[best[own, k]].mean(0)) / 3
            for y in DONOR_YEARS:
                s = np.flatnonzero((r.dates >= f"{y + 1}-06-01") & (r.dates < f"{y + 7}-06-01"))
                if np.isfinite(r.q[b, s]).sum() >= 730:
                    f = families(b, p, sims, y, s)
                    if f is not None:
                        donor.append((k, b, f))
        if not use[b]:
            continue
        g = sims[best[own, own]].mean(0)
        avg = (lstm_out[b] + lgb_out[b] + g) / 3
        for y in YEARS:
            f = families(b, avg, sims, y, te)
            if f is not None:
                target.append((b, y, f))
        o = r.q[b, te]

        def add(name, year, sim):
            pk, mx = peaks.yearly_peaks(o, sim, water_year), peaks.yearly_maximum_bias(o, sim, water_year)
            flood.append((r.ids[b], r.system[b], name, year, peaks.high_flow_bias(o, sim), np.median(mx) if len(mx) else np.nan,
                          np.median(pk[:, 0]) if len(pk) else np.nan, np.median(np.abs(pk[:, 0])) if len(pk) else np.nan,
                          pk[:, 1].mean() if len(pk) else np.nan, len(pk)))

        for name, p in (("LSTM", lstm_out[b]), ("LightGBM", lgb_out[b]), ("GR4J, regional", g), ("Average", avg),
                        ("LSTM with own 23-year record", gauged[b])):
            add(name, 0, p[te])
        for (plan, days, month), name in ((("run", 30, 8), "Average + 30 days in August"), (("run", 365, 6), "Average + a full year")):
            a = believed[plan, days, month, own]
            for y in YEARS:
                t = campaign_days(r, y, month, (plan, days))
                if np.isfinite(r.q[b, t]).mean() >= 0.9:
                    add(name, y, ((1 - a) * avg + a * local_sim(sims, r.q[b], t))[te])
        if b % 40 == 0:
            print(b, flush=True)

    fl = pd.DataFrame(flood, columns=["catchment", "system", "model", "year", "high_flow_bias", "maximum_bias", "peak_bias", "peak_error", "caught", "peaks"])
    fl.to_csv(C.RES / "flood_scores.csv", index=False, float_format="%.4f")

    rows, chosen = [], []
    for i, kind in enumerate(("fixed", "responsive")):
        for j, rule in enumerate(RULES):
            for k in folds:
                G = np.array([f[i, j] for kk, _, f in donor if kk == k])
                m, med = trust.choose(G - G[:, :1], np.array([b for kk, b, _ in donor if kk == k]))
                chosen.append((kind, rule, k, trust.GRID[m], med[m]))
                rows += [(r.ids[b], r.system[b], y, kind, rule, trust.GRID[m], f[i, j, m], f[i, j, 0]) for b, y, f in target if r.fold[b] == k]
    pd.DataFrame(chosen, columns=["visits", "method", "fold", "trust", "donor_gain"]).to_csv(C.RES / "visit_trust.csv", index=False, float_format="%.4f")
    v = pd.DataFrame(rows, columns=["catchment", "system", "year", "visits", "method", "trust", "kge", "kge_without"])
    v.to_csv(C.RES / "visit_scores.csv", index=False, float_format="%.4f")
    tables(fl, v)


def tables(fl, v):
    fl = fl.assign(high_flow_error=fl.high_flow_bias.abs())
    cols = ["high_flow_bias", "high_flow_error", "maximum_bias", "peak_bias", "peak_error", "caught"]
    per = fl.groupby(["model", "catchment", "system"])[cols].median().reset_index()
    rows = [(m, c, *score.boot_median(d[c], d.system), d[c].notna().sum()) for m, d in per.groupby("model") for c in cols]
    base = per[per.model == "Average"].set_index("catchment")
    for m in ("Average + 30 days in August", "Average + a full year", "LSTM"):
        d = per[per.model == m]
        for c in ("high_flow_error", "peak_error", "caught"):
            x = d[c].to_numpy() - base[c].reindex(d.catchment).to_numpy()
            rows.append((f"{m}, minus Average", c, *score.boot_median(x, d.system), np.isfinite(x).sum()))
    t = pd.DataFrame(rows, columns=["model", "score", "median", "low", "high", "catchments"])
    t.to_csv(C.RES / "table_floods.csv", index=False, float_format="%.4f")
    print(t.round(3).to_string())

    p = v.assign(gain=v.kge - v.kge_without).pivot_table(index=["method", "catchment", "system", "year"], columns="visits", values="gain")
    p["responsive minus fixed"] = p.responsive - p.fixed
    per = p.groupby(["method", "catchment", "system"]).median().reset_index()
    rows = [(m, c, *score.boot_median(d[c], d.system), len(d)) for m, d in per.groupby("method") for c in ("fixed", "responsive", "responsive minus fixed")]
    t = pd.DataFrame(rows, columns=["method", "visits", "gain", "low", "high", "catchments"])
    t.to_csv(C.RES / "table_visits.csv", index=False, float_format="%.4f")
    print(t.round(3).to_string())


if __name__ == "__main__":
    main()
