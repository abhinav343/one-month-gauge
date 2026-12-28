"""The usual alternative: keep training the LSTM on the campaign days.

Step size and which layers to train are chosen on donor rivers in the training
years (models `pair*`, which never saw them), then applied once to the targets.
"""
import copy
import itertools

import numpy as np
import pandas as pd
import torch

from evaluate import campaign_days
from one_month_gauge import config as C
from one_month_gauge import data, lstm, score

SETTINGS = [(what, lr) for what in ("head", "all") for lr in (1e-4, 5e-4, 2e-3)]
STEPS = 30
PLANS = [(("run", 30), 8), (("run", 30), 2), (("run", 365), 6)]


def load_model(name, n_in):
    d = torch.load(C.ART / f"{name}.pt", weights_only=False)
    net = lstm.RunoffLSTM(n_in)
    net.load_state_dict(d["state"])
    net.eval()  # without this, dropout blurs every prediction
    return net, d["sc"]


def tune(net, z, q, t, what, lr):
    """z, q: one catchment. t: day numbers in the campaign."""
    net = copy.deepcopy(net)
    net.eval()  # no dropout: very few days
    params = net.head.parameters() if what == "head" else net.parameters()
    opt = torch.optim.Adam(params, lr=lr)
    x = torch.from_numpy(z[None, t[0] - C.WARMUP : t[-1] + 1])
    y = torch.from_numpy(q[t[0] : t[-1] + 1])
    ok = torch.isfinite(y)
    w = float(np.nanstd(q[t]) + 0.1)
    for _ in range(STEPS):
        loss = (((net(x)[0, C.WARMUP :] - torch.nan_to_num(y)) / w)[ok] ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net


@torch.no_grad()
def run(net, z, days):
    a, b = np.flatnonzero(days)[[0, -1]]
    out = np.full(len(z), np.nan, np.float32)
    out[a : b + 1] = net(torch.from_numpy(z[None, a - C.WARMUP : b + 1]))[0, C.WARMUP :].numpy()
    return out


def main():
    torch.set_num_threads(1)
    r = data.load()
    n_in = r.x.shape[2] + r.static.shape[1]

    # 1. choose settings on donors: gauge in 2002-03, score 1991-2001
    past = r.days(("1991-06-01", "2001-05-31"))
    rows = []
    for j, k in itertools.combinations(range(C.N_FOLDS), 2):
        net, sc = load_model(f"pair{j}{k}", n_in)
        z = sc(r.x, r.static)
        pool = np.flatnonzero((r.fold == j) & (np.isfinite(r.q[:, past]).sum(1) > 1500))
        for b in np.random.default_rng(j * 10 + k).permutation(pool)[:10]:
            k0 = score.kge(r.q[b, past], run(net, z[b], past)[past])
            for plan, month in PLANS:
                t = campaign_days(r, 2002, month, plan)
                if np.isfinite(r.q[b, t]).mean() < 0.9:
                    continue
                for what, lr in SETTINGS:
                    m = tune(net, z[b], r.q[b], t, what, lr)
                    rows.append((plan[1], month, what, lr, score.kge(r.q[b, past], run(m, z[b], past)[past]) - k0))
    d = pd.DataFrame(rows, columns=["days", "month", "what", "lr", "gain"])
    g = d.groupby(["days", "month", "what", "lr"]).gain.median().reset_index()
    g.to_csv(C.RES / "finetune_choice.csv", index=False, float_format="%.4f")
    best = {k: v.loc[v.gain.idxmax(), ["what", "lr"]].tolist() for k, v in g.groupby("days")}
    print(g.to_string(), "\nchosen:", best, flush=True)

    # 2. apply to the target rivers
    te = r.days(C.TEST)
    use = np.flatnonzero(np.isfinite(r.q[:, te]).sum(1) >= 1095)
    out = []
    models = {(k, s): load_model(f"out{k}s{s}", n_in) for k in range(C.N_FOLDS) for s in (1, 2, 3)}
    for b in use:
        zs = {s: models[r.fold[b], s][1](r.x[[b]], r.static[[b]])[0] for s in (1, 2, 3)}
        for (plan, month), year in itertools.product(PLANS, (2004, 2005, 2006)):
            t = campaign_days(r, year, month, plan)
            ok = np.isfinite(r.q[b, t])
            if ok.mean() < 0.9:
                continue
            what, lr = best[plan[1]]
            sim = np.mean([run(tune(models[r.fold[b], s][0], zs[s], r.q[b], t, what, lr), zs[s], te) for s in (1, 2, 3)], 0)
            o = r.q[b, te]
            out.append((r.ids[b], r.system[b], plan[0], plan[1], month, year, "Fine-tuned LSTM", ok.sum(),
                        score.kge(o, sim[te]), score.nse(o, sim[te]), score.volume_error(o, sim[te])))
    pd.DataFrame(out, columns=["catchment", "system", "plan", "days", "month", "year", "method", "n_obs", "kge", "nse", "volume_error"]).to_csv(
        C.RES / "finetune_scores.csv", index=False, float_format="%.4f")
    print("done", len(out))


if __name__ == "__main__":
    main()
