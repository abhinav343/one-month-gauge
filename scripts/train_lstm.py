"""Train every LSTM the experiment needs and save its predictions.

  out{k}      trained without fold k, predicts fold k                (main result)
  pair{j}{k}  trained without folds j and k, predicts both           (honest donor errors)
  gauged      trained on every river's 1981-2004 record              (reference only)
"""
import itertools
import sys
import time

import numpy as np
import torch

from one_month_gauge import config as C
from one_month_gauge import data, lstm, score


def main(which):
    torch.set_num_threads(1)
    r = data.load()
    tr = r.days(C.TRAIN)
    C.ART.mkdir(exist_ok=True)
    jobs = [("pair%d%d" % p, p, 0) for p in itertools.combinations(range(C.N_FOLDS), 2)]
    jobs += [(f"out{k}s{s}", (k,), s) for s in (1, 2, 3) for k in range(C.N_FOLDS)]
    jobs += [(f"gaugeds{s}", (), s) for s in (1, 2, 3)]
    part, n = which
    for name, left_out, seed in jobs[part::n]:
        f = C.ART / f"{name}.npz"
        if f.exists():
            continue
        t = time.time()
        donors = np.flatnonzero(~np.isin(r.fold, left_out) & (r.meta.train_days.loc[r.ids].to_numpy() >= 365))
        target = np.flatnonzero(np.isin(r.fold, left_out)) if left_out else np.arange(len(r.ids))
        sc = lstm.Scaler(r.x[donors], r.static[donors], tr)
        z = sc(r.x, r.static)
        log = []

        def on_epoch(ep, net, pair=name.startswith("pair")):
            if pair and (ep + 1) % 5 == 0:  # donor-only signal for choosing the number of epochs
                p = lstm.predict(net, z[target][:, : tr.nonzero()[0][-1] + 1])
                k = score.each(score.kge, r.q[target][:, : p.shape[1]], p, tr[: p.shape[1]])
                log.append((ep + 1, np.nanmedian(k)))

        net = lstm.train(z, r.q, donors, tr, seed, on_epoch=on_epoch)
        np.savez(f, target=target, pred=lstm.predict(net, z[target]), log=np.array(log))
        torch.save({"state": net.state_dict(), "sc": sc}, C.ART / f"{name}.pt")
        print(name, len(donors), f"{time.time() - t:.0f}s", log, flush=True)


if __name__ == "__main__":
    a = sys.argv[1] if len(sys.argv) > 1 else "0/1"
    main(tuple(int(v) for v in a.split("/")))
