"""GR4J, the standard 4-parameter daily water balance model (Perrin et al. 2003)."""
from __future__ import annotations

import numpy as np
from numba import njit, prange
from scipy.stats import qmc


@njit(cache=True, fastmath=False)
def simulate(p, e, x1, x2, x3, x4):
    """p, e in mm/day. x1 soil store (mm), x2 exchange (mm/day), x3 routing store (mm), x4 days."""
    n1, n2 = int(np.ceil(x4)), int(np.ceil(2 * x4))
    uh1, uh2 = np.zeros(n1), np.zeros(n2)
    prev = 0.0
    for t in range(1, n1 + 1):
        c = 1.0 if t >= x4 else (t / x4) ** 2.5
        uh1[t - 1] = c - prev
        prev = c
    prev = 0.0
    for t in range(1, n2 + 1):
        if t <= x4:
            c = 0.5 * (t / x4) ** 2.5
        elif t < 2 * x4:
            c = 1 - 0.5 * (2 - t / x4) ** 2.5
        else:
            c = 1.0
        uh2[t - 1] = c - prev
        prev = c
    s, r = 0.6 * x1, 0.6 * x3
    b1, b2 = np.zeros(n1), np.zeros(n2)
    q = np.empty(len(p))
    for t in range(len(p)):
        if p[t] >= e[t]:
            pn, en = p[t] - e[t], 0.0
            w = np.tanh(min(pn / x1, 13.0))
            ps = x1 * (1 - (s / x1) ** 2) * w / (1 + s / x1 * w)
            es = 0.0
        else:
            pn, en = 0.0, e[t] - p[t]
            w = np.tanh(min(en / x1, 13.0))
            es = s * (2 - s / x1) * w / (1 + (1 - s / x1) * w)
            ps = 0.0
        s = s - es + ps
        perc = s * (1 - (1 + (4.0 / 9.0 * s / x1) ** 4) ** -0.25)
        s -= perc
        pr = perc + pn - ps
        for k in range(n1 - 1):
            b1[k] = b1[k + 1]
        b1[n1 - 1] = 0.0
        for k in range(n1):
            b1[k] += uh1[k] * 0.9 * pr
        for k in range(n2 - 1):
            b2[k] = b2[k + 1]
        b2[n2 - 1] = 0.0
        for k in range(n2):
            b2[k] += uh2[k] * 0.1 * pr
        f = x2 * (r / x3) ** 3.5
        r = max(0.0, r + b1[0] + f)
        qr = r * (1 - (1 + (r / x3) ** 4) ** -0.25)
        r -= qr
        q[t] = qr + max(0.0, b2[0] + f)
    return q


@njit(parallel=True, cache=True)
def simulate_many(p, e, pars):
    out = np.empty((len(pars), len(p)), dtype=np.float32)
    for i in prange(len(pars)):
        out[i] = simulate(p, e, pars[i, 0], pars[i, 1], pars[i, 2], pars[i, 3])
    return out


def parameter_sets(n: int, seed: int = 0) -> np.ndarray:
    """Even spread over the usual ranges, including the drier end needed in India."""
    u = qmc.Sobol(4, seed=seed).random(n)
    return np.column_stack([
        np.exp(np.log(50) + u[:, 0] * np.log(3000 / 50)),
        -8 + u[:, 1] * 11,
        np.exp(np.log(5) + u[:, 2] * np.log(500 / 5)),
        0.6 + u[:, 3] * 5.4,
    ])
