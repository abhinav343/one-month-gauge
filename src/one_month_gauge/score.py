"""Scores and intervals."""
from __future__ import annotations

import numpy as np


def kge(obs, sim) -> float:
    ok = np.isfinite(obs) & np.isfinite(sim)
    o, s = obs[ok].astype(float), sim[ok].astype(float)
    if len(o) < 30 or o.std() == 0 or o.mean() == 0:
        return np.nan
    r = np.corrcoef(o, s)[0, 1] if s.std() > 0 else 0.0
    return 1 - np.sqrt((r - 1) ** 2 + (s.std() / o.std() - 1) ** 2 + (s.mean() / o.mean() - 1) ** 2)


def nse(obs, sim) -> float:
    ok = np.isfinite(obs) & np.isfinite(sim)
    o, s = obs[ok].astype(float), sim[ok].astype(float)
    if len(o) < 30 or o.std() == 0:
        return np.nan
    return 1 - ((o - s) ** 2).sum() / ((o - o.mean()) ** 2).sum()


def volume_error(obs, sim) -> float:
    """Absolute error in total water, as a share of the true total."""
    ok = np.isfinite(obs) & np.isfinite(sim)
    return abs(sim[ok].sum() / obs[ok].sum() - 1) if obs[ok].sum() > 0 else np.nan


def each(f, q, sim, days):
    return np.array([f(o[days], s[days]) for o, s in zip(q, sim)])


def boot_median(values, system, n=4000, seed=0):
    """Median and 95% interval, resampling whole river systems."""
    v, g = np.asarray(values, float), np.asarray(system)
    ok = np.isfinite(v)
    v, g = v[ok], g[ok]
    groups = [v[g == u] for u in np.unique(g)]
    rng = np.random.default_rng(seed)
    b = [np.median(np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])) for _ in range(n)]
    return float(np.median(v)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
