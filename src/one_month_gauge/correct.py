"""Adjusting a regional prediction with a few days of local measurements.

Work with square-root runoff s = sqrt(q), where errors are closer to even.
For catchment b on day t, with regional prediction p:

    s(t) = w_b . f(t) + e(t),   f = [sqrt(p), 30-day average of sqrt(p), long-run average of sqrt(p)]

w_b varies between catchments around a mean with covariance `cov`, both learned
from donor catchments whose predictions came from models that never saw them.
e(t) is an AR(1) process: consecutive days carry nearly the same information,
so 30 days in a row count for far fewer than 30 independent days.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import lfilter


def features(pred):
    """[catchment, day] -> [catchment, day, 3]. Uses predictions only."""
    s = np.sqrt(np.maximum(pred, 0)).astype(float)
    a = 1 / 30
    slow = lfilter([a], [1, a - 1], s, axis=1, zi=(1 - a) * s[:, :1])[0]
    return np.stack([s, slow, np.repeat(s.mean(1, keepdims=True), s.shape[1], 1)], -1)


@dataclass
class Prior:
    mean: np.ndarray
    cov: np.ndarray
    rho: float      # day-to-day correlation of the error
    sd: float       # error size relative to the long-run average of sqrt(p)
    smear: float    # makes back-transformed totals right on average over donors


def _ar1_whiten(F, s, days, rho):
    """Remove AR(1) correlation; `days` are day numbers, so gaps weaken the link."""
    gap = np.diff(days)
    c = rho ** gap
    k = 1 / np.sqrt(1 - c**2)
    Fw = np.vstack([F[:1], (F[1:] - c[:, None] * F[:-1]) * k[:, None]])
    sw = np.concatenate([s[:1], (s[1:] - c * s[:-1]) * k])
    return Fw, sw


def fit_prior(pred, q, days, min_days=730) -> Prior:
    """Learn how donors usually depart from their out-of-sample predictions."""
    F = features(pred)
    d = np.flatnonzero(days)
    rows, W, V, R, S = [], [], [], [], []
    for b in range(len(q)):
        t = d[np.isfinite(q[b, d])]
        if len(t) >= min_days:
            rows.append((b, t))
    start = np.array([1.0, 0.0, 0.0])
    ridge = np.eye(3) * 1e-3
    for b, t in rows:
        s, f = np.sqrt(q[b, t]), F[b, t]
        lvl = f[0, 2]
        w = start + np.linalg.solve(f.T @ f / len(t) + ridge * lvl**2, f.T @ (s - f @ start) / len(t))
        e = s - f @ w
        one = np.diff(t) == 1
        R.append(np.sum(e[1:][one] * e[:-1][one]) / np.sum(e[:-1][one] ** 2))
        S.append(e.std() / lvl)
    rho, sd = float(np.clip(np.median(R), 0, 0.995)), float(np.median(S))
    for b, t in rows:  # weights again, now weighted correctly, with their own uncertainty
        s, f = np.sqrt(q[b, t]), F[b, t]
        fw, sw = _ar1_whiten(f, s, t, rho)
        A = fw.T @ fw + ridge * f[0, 2] ** 2
        W.append(start + np.linalg.solve(A, fw.T @ (sw - fw @ start)))
        V.append(np.linalg.inv(A) * (sd * f[0, 2]) ** 2)
    W, V = np.array(W), np.array(V)
    mean = np.median(W, 0)
    dev = np.clip(W - mean, *np.percentile(W - mean, [2.5, 97.5], axis=0))
    cov = dev.T @ dev / len(W) - np.median(V, 0)
    lam, U = np.linalg.eigh((cov + cov.T) / 2)
    cov = (U * np.maximum(lam, 1e-4)) @ U.T
    ratio = []
    for b, t in rows:
        ratio.append(q[b, t].sum() / max((np.maximum(F[b, t] @ mean, 0) ** 2).sum(), 1e-9))
    return Prior(mean, cov, rho, sd, float(np.median(ratio)))


def update(prior: Prior, F, q, t):
    """Posterior mean and covariance of one catchment's weights after observing days t."""
    t = t[np.isfinite(q[t])]
    if len(t) == 0:
        return prior.mean, prior.cov
    s, f = np.sqrt(q[t]), F[t]
    fw, sw = _ar1_whiten(f, s, t, prior.rho)
    noise = (prior.sd * f[0, 2]) ** 2
    Pinv = np.linalg.inv(prior.cov)
    C = np.linalg.inv(Pinv + fw.T @ fw / noise)
    return C @ (Pinv @ prior.mean + fw.T @ sw / noise), C


def apply(prior: Prior, F, w):
    return np.maximum(F @ w, 0) ** 2 * prior.smear


def ratio(pred, q, t, limit=5.0):
    """The simplest correction: scale to match the measured total."""
    t = t[np.isfinite(q[t])]
    if len(t) == 0 or pred[t].sum() <= 0:
        return 1.0
    return float(np.clip(q[t].sum() / pred[t].sum(), 1 / limit, limit))
