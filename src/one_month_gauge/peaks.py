"""How well are floods predicted? And on which days would a person go and measure?"""
import numpy as np

HIGH = 0.02  # the highest 2% of days


def _pairs(obs, sim):
    ok = np.isfinite(obs) & np.isfinite(sim)
    return obs[ok].astype(float), sim[ok].astype(float)


def high_flow_bias(obs, sim) -> float:
    """Total of the highest 2% of predicted days over that of measured days, minus 1 (Yilmaz et al. 2008)."""
    o, s = _pairs(obs, sim)
    n = max(int(round(HIGH * len(o))), 1)
    top = np.sort(o)[-n:].sum()
    return np.sort(s)[-n:].sum() / top - 1 if top > 0 else np.nan


def yearly_peaks(obs, sim, years, reach=2, min_days=300):
    """(relative size error, caught) for each year's highest measured day; NaN rows are left out.

    `years` labels every day. The prediction gets `reach` days either side."""
    ok = np.isfinite(sim)
    limit = np.quantile(sim[ok], 1 - HIGH)
    out = []
    for y in np.unique(years):
        d = np.flatnonzero((years == y) & np.isfinite(obs))
        if len(d) < min_days or obs[d].max() <= 0:
            continue
        p = d[obs[d].argmax()]
        near = np.nanmax(sim[max(p - reach, 0) : p + reach + 1])
        out.append((near / obs[p] - 1, near >= limit))
    return np.array(out, float).reshape(-1, 2)


def yearly_maximum_bias(obs, sim, years, min_days=300):
    """Highest predicted day over highest measured day of the same year, minus 1. Size only: timing does not matter."""
    out = []
    for y in np.unique(years):
        d = np.flatnonzero((years == y) & np.isfinite(obs))
        if len(d) >= min_days and obs[d].max() > 0:
            out.append(sim[d].max() / obs[d].max() - 1)
    return np.array(out)


def responsive_visits(pred, first, last, limit, n=5, wait=10, close=5):
    """Day numbers of n visits between first and last, deciding each day from that day's prediction only.

    Go when the prediction is above `limit` and `wait` days have passed. Visits still unused go into
    fixed slots at the end, `close` days apart, the last one on `last`."""
    days = []
    for t in range(first, last + 1):
        left = n - len(days)
        if left == 0:
            break
        if t >= last - close * (left - 1):  # the remaining visits just fit
            days.append(t)
        elif pred[t] > limit and (not days or t - days[-1] >= wait):
            days.append(t)
    return np.array(days)
