"""Learn the trust values on donors, then score them once on the target rivers."""
import itertools

import numpy as np
import pandas as pd

from evaluate import N_SETS, PLANS, TOP, YEARS, GR4J, campaign_days, lightgbm_pairs, lightgbm_predictions, lstm_predictions
from one_month_gauge import config as C
from one_month_gauge import correct, data, gr4j, trust

DONOR_YEARS = (1988, 1991, 1994, 1997)  # campaign, then scored over the next 6 water years


def local_sim(sims, q, t):
    """Average of the parameter sets that fit days t best."""
    t = t[np.isfinite(q[t])]
    return sims[np.argsort(GR4J.errors(sims[:, t], q[t]))[:TOP]].mean(0)


def cases(r, b, preds, sims, year, plan, month, score_days):
    """KGE of both families for one catchment and campaign; preds is a list of base predictions."""
    t = campaign_days(r, year, month, plan)
    q = r.q[b]
    if np.isfinite(q[t]).mean() < 0.9:
        return None
    loc = local_sim(sims, q, t)[score_days]
    out = []
    for p in preds:
        fam = [trust.ratio_family(p[score_days], correct.ratio(p, q, t)), trust.blend_family(p[score_days], loc)]
        out.append([trust.kge_many(q[score_days], f) for f in fam])
    return np.array(out)  # [base, rule, trust]


def main():
    """Two starting points without measurements: the LSTM alone, and the average of LSTM, LightGBM and regional GR4J."""
    r = data.load()
    tr = r.days(C.TRAIN)
    lstm_out, _, lstm_pair = lstm_predictions(r)
    lgb_out, lgb_pair = lightgbm_predictions(r, tr), lightgbm_pairs(r, tr)
    te = np.flatnonzero(r.days(C.TEST))
    P = gr4j.parameter_sets(N_SETS)
    simulate = lambda b: gr4j.simulate_many(r.x[b, :, 0].astype(float), r.x[b, :, 6].astype(float), P)
    use = np.isfinite(r.q[:, te]).sum(1) >= 1095
    n, folds = len(r.ids), range(C.N_FOLDS)

    full = np.full((n, N_SETS), np.nan)
    for b in range(n):
        t = np.flatnonzero(tr & np.isfinite(r.q[b]))
        if len(t) > 365:
            full[b] = GR4J.errors(simulate(b)[:, t], r.q[b, t])
    # GR4J sets that work best over rivers outside folds j and k
    best = {(j, k): np.argsort(np.nanmedian(full[~np.isin(r.fold, (j, k))], 0))[:TOP] for j in folds for k in folds}

    donor, target = [], []
    for b in range(n):
        sims, own = simulate(b), r.fold[b]
        others = [k for k in folds if k != own]
        start = []
        for k in others:
            g = sims[best[own, k]].mean(0)
            start += [lstm_pair[k, b], (lstm_pair[k, b] + lgb_pair[k, b] + g) / 3]
        for (plan, month), y in itertools.product(PLANS, DONOR_YEARS):
            s = np.flatnonzero((r.dates >= f"{y + 1}-06-01") & (r.dates < f"{y + 7}-06-01"))
            if np.isfinite(r.q[b, s]).sum() < 730:
                continue
            c = cases(r, b, start, sims, y, plan, month, s)
            if c is not None:
                donor += [(k, b, plan, month, c[2 * i : 2 * i + 2]) for i, k in enumerate(others)]
        if use[b]:
            avg = (lstm_out[b] + lgb_out[b] + sims[best[own, own]].mean(0)) / 3
            for (plan, month), y in itertools.product(PLANS, YEARS):
                c = cases(r, b, [lstm_out[b], avg], sims, y, plan, month, te)
                if c is not None:
                    target.append((b, plan, month, y, c))
        if b % 40 == 0:
            print(b, flush=True)

    rows, scored = [], []
    for plan, month in PLANS:
        for k in folds:
            d = [(b, g) for kk, b, p, m, g in donor if kk == k and p == plan and m == month]
            G, grp = np.array([g for _, g in d]), np.array([b for b, _ in d])
            for h, base in enumerate(("LSTM", "Average")):
                for i, rule in enumerate(("Trusted ratio", "Trusted GR4J blend")):
                    x = G[:, h, i]
                    j, med = trust.choose(x - x[:, :1], grp)
                    rows.append((base, plan[0], plan[1], month, k, rule, trust.GRID[j], med[j], med[-1], len(np.unique(grp))))
                    for b, p, m, y, g in target:
                        if r.fold[b] == k and p == plan and m == month:
                            scored.append((base, r.ids[b], r.system[b], plan[0], plan[1], month, y, rule, trust.GRID[j], g[h, i, j], g[h, i, 0], g[h, i, -1]))
    pd.DataFrame(rows, columns=["base", "plan", "days", "month", "fold", "method", "trust", "donor_gain", "donor_gain_full_trust", "donors"]).to_csv(
        C.RES / "trust_values.csv", index=False, float_format="%.4f")
    pd.DataFrame(scored, columns=["base", "catchment", "system", "plan", "days", "month", "year", "method", "trust", "kge", "kge_without", "kge_full_trust"]).to_csv(
        C.RES / "trust_scores.csv", index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
