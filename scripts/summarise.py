"""Tables behind the README, from the per-catchment scores.

One value per catchment is the median over the (up to three) campaign years, then
the median over catchments. The first run used the mean over years; see docs/design.md."""
import pandas as pd

from one_month_gauge import config as C
from one_month_gauge import score

pd.set_option("display.width", 200)
KEY = ["base", "method", "plan", "days", "month"]


def per_catchment(c):
    """Score and change against no measurements: median over campaign years, one row per catchment."""
    b = c[c.method == "No measurements"].set_index("catchment").kge
    lstm = c[c.plan != "none"].copy()
    lstm["kge_without"], lstm["base"] = lstm.catchment.map(b), "LSTM"
    t = pd.read_csv(C.RES / "trust_scores.csv")
    d = pd.concat([lstm, t, t.assign(method=t.method.str.replace("Trusted", "Fully believed"), kge=t.kge_full_trust)])
    d["gain"] = d.kge - d.kge_without
    return d.groupby([*KEY, "catchment", "system"])[["kge", "kge_without", "gain"]].median().reset_index()


def main():
    u = pd.read_csv(C.RES / "ungauged_scores.csv")
    rows = [(m, s, *score.boot_median(g.value, g.system), g.value.notna().sum()) for (m, s), g in u.groupby(["model", "score"])]
    t = pd.DataFrame(rows, columns=["model", "score", "median", "low", "high", "catchments"])
    t.to_csv(C.RES / "table_ungauged.csv", index=False, float_format="%.4f")
    print(t.pivot(index="model", columns="score", values="median").sort_values("kge").round(2))
    k = u[u.score == "kge"].pivot(index="catchment", columns="model", values="value")
    sys_ = k.index // 1000
    for m in k.columns:
        if m != "LSTM":
            print("LSTM minus", m, [round(v, 3) for v in score.boot_median(k["LSTM"] - k[m], sys_)])

    c = pd.read_csv(C.RES / "campaign_scores.csv")
    f = C.RES / "finetune_scores.csv"
    if f.exists():
        c = pd.concat([c, pd.read_csv(f)])
    g = per_catchment(c)
    rows = []
    for key, d in g.groupby(KEY):
        rows.append((*key, *score.boot_median(d.gain, d.system), d.kge.median(), d.kge_without.median(),
                     (d.gain > 1e-6).mean(), (d.gain < -1e-6).mean(), len(d)))
    t = pd.DataFrame(rows, columns=[*KEY, "gain", "low", "high", "kge", "kge_without", "better", "worse", "catchments"])
    t.to_csv(C.RES / "table_campaigns.csv", index=False, float_format="%.4f")
    print(t.round(3).to_string())

    # the comparisons fixed in advance: first with the planned method, then with the later rules
    rows = []
    for base, method in (("LSTM", "Bayesian correction"), ("LSTM", "Trusted ratio"), ("LSTM", "Trusted GR4J blend"), ("LSTM", "Fine-tuned LSTM"),
                         ("Average", "Trusted ratio"), ("Average", "Trusted GR4J blend")):
        q = g[(g.base == base) & (g.method == method) & (g.plan == "run") & (g.days == 30)]
        b = q.pivot(index="catchment", columns="month", values="gain")
        for name, v in (("30 days in August against none", b[8]), ("30 days in February against none", b[2]), ("August minus February", b[8] - b[2])):
            v = v.dropna()
            rows.append((base, method, name, *score.boot_median(v, v.index // 1000), len(v)))
    out = pd.DataFrame(rows, columns=["base", "method", "comparison", "gain", "low", "high", "catchments"])
    out.to_csv(C.RES / "main_result.csv", index=False, float_format="%.4f")
    print(out.round(3).to_string())

    # plans against each other, river by river
    q = g[(g.base == "Average") & (g.method == "Trusted GR4J blend")].set_index(["plan", "days", "month", "catchment"]).gain
    aug = q.loc["run", 30, 8]
    pairs = [(f"August minus {n}, 30 days", aug, q.loc["run", 30, m]) for n, m in
             (("February", 2), ("June", 6), ("July", 7), ("September", 9), ("October", 10))]
    pairs += [("30 days in August minus 5 single days", aug, q.loc["visits", 5, 6]), ("5 days in a row in August minus 5 single days", q.loc["run", 5, 8], q.loc["visits", 5, 6]),
              ("a full year minus 30 days in August", q.loc["run", 365, 6], aug)]
    w = []
    for n, a, b in pairs:
        v = (a - b).dropna()
        w.append((n, *score.boot_median(v, v.index // 1000), len(v)))
    w = pd.DataFrame(w, columns=["comparison", "difference", "low", "high", "catchments"])
    w.to_csv(C.RES / "table_pairs.csv", index=False, float_format="%.4f")
    print(w.round(3).to_string())

    # who gains: by starting skill and by reservoirs
    storage = pd.read_csv(C.DATA / "attributes_csv/camels_ind_anth.csv").set_index("gauge_id").total_storage.fillna(0)
    area = pd.read_csv(C.DATA / "attributes_csv/camels_ind_topo.csv").set_index("gauge_id").ghi_area
    d = g[(g.base == "Average") & (g.method == "Trusted GR4J blend") & (g.plan == "run") & (g.days == 30) & (g.month == 8)].set_index("catchment")
    mm = (storage / area / 1e3).reindex(d.index)
    rows = [("poor start, below 0.3", d[d.kge_without < 0.3]), ("0.3 or better", d[d.kge_without >= 0.3]),
            ("less reservoir storage than the median", d[mm <= mm.median()]), ("more reservoir storage", d[mm > mm.median()])]
    w = pd.DataFrame([(n, *score.boot_median(x.gain, x.system), x.kge_without.median(), len(x)) for n, x in rows],
                     columns=["group", "gain", "low", "high", "kge_without", "catchments"])
    w.to_csv(C.RES / "table_groups.csv", index=False, float_format="%.4f")
    print(w.round(3).to_string())


if __name__ == "__main__":
    main()
