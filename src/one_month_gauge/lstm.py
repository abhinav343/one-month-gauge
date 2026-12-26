"""Regional LSTM: daily weather and fixed terrain in, runoff out."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from . import config as C


class RunoffLSTM(nn.Module):
    def __init__(self, n_in: int, hidden: int = C.HIDDEN):
        super().__init__()
        self.lstm = nn.LSTM(n_in, hidden, batch_first=True)
        self.drop = nn.Dropout(C.DROPOUT)
        self.head = nn.Linear(hidden, 1)
        n = hidden
        with torch.no_grad():  # a forget gate that starts open helps long memory
            self.lstm.bias_ih_l0[n : 2 * n] = 3.0

    def forward(self, x):
        h, _ = self.lstm(x)
        return nn.functional.softplus(self.head(self.drop(h))).squeeze(-1)


class Scaler:
    """Mean and spread of inputs, learned from donor rivers in training years."""

    def __init__(self, x, static, day_mask):
        v = np.log1p(x[:, day_mask, 0])
        z = x[:, day_mask].reshape(-1, x.shape[2])
        self.m, self.s = z.mean(0), z.std(0) + 1e-6
        self.m[0], self.s[0] = v.mean(), v.std()
        self.sm, self.ss = static.mean(0), static.std(0) + 1e-6

    def __call__(self, x, static):
        x = x.copy()
        x[..., 0] = np.log1p(x[..., 0])
        z = (x - self.m) / self.s
        st = np.clip((static - self.sm) / self.ss, -4, 4)
        return np.concatenate([z, np.repeat(st[:, None], z.shape[1], 1)], -1).astype(np.float32)


def chunks(q, days, warmup=C.WARMUP, length=C.CHUNK, stride=None):
    """(catchment, start) pairs whose scored part has at least 60 observed days."""
    idx = np.flatnonzero(days)
    first, last = idx[0], idx[-1]
    out = []
    for b in range(q.shape[0]):
        for s in range(first, last - length + 2, stride or length):
            if s - warmup >= 0 and np.isfinite(q[b, s : s + length]).sum() >= 60:
                out.append((b, s))
    return out


def train(z, q, donors, days, seed, epochs=C.EPOCHS, on_epoch=None, hidden=C.HIDDEN):
    """z: scaled inputs of every catchment; only rows in `donors` are used."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = RunoffLSTM(z.shape[2], hidden)
    opt = torch.optim.Adam(net.parameters(), lr=C.LR[0][1])
    first, last = np.flatnonzero(days)[[0, -1]]
    sd = np.nanstd(np.where(days, q, np.nan), axis=1) + 0.1
    base = [(b, s) for b, s in chunks(q, days) if b in set(donors.tolist())]
    for ep in range(epochs):
        for g in opt.param_groups:
            g["lr"] = [lr for e, lr in C.LR if ep >= e][-1]
        order = rng.permutation(len(base))
        net.train()
        for i in range(0, len(order) - C.BATCH // 2, C.BATCH):
            xb, yb, wb = [], [], []
            for j in order[i : i + C.BATCH]:
                b, s = base[j]
                # random shift, kept inside the training years
                s = int(np.clip(s + rng.integers(-180, 181), max(first, C.WARMUP), last - C.CHUNK + 1))
                xb.append(z[b, s - C.WARMUP : s + C.CHUNK])
                yb.append(q[b, s : s + C.CHUNK])
                wb.append(sd[b])
            y = torch.from_numpy(np.stack(yb))
            ok = torch.isfinite(y)
            if not ok.any():
                continue
            p = net(torch.from_numpy(np.stack(xb)))[:, C.WARMUP :]
            w = torch.tensor(np.array(wb), dtype=torch.float32)[:, None]
            loss = ((((p - torch.nan_to_num(y)) / w) ** 2) * ok).sum() / ok.sum()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        if on_epoch:
            on_epoch(ep, net)
    return net


@torch.no_grad()
def predict(net, z, batch=16):
    """Runoff for every day, one continuous run per catchment."""
    net.eval()
    return np.concatenate([net(torch.from_numpy(z[i : i + batch])).numpy() for i in range(0, len(z), batch)])
