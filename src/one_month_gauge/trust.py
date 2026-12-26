"""How far should a short campaign be believed? Learned from donor rivers only.

Two one-number rules:
  ratio: multiply the LSTM by (measured / predicted) ** trust
  blend: (1 - trust) * LSTM + trust * GR4J fitted to the campaign days

trust = 0 ignores the campaign and 1 believes it fully. For each kind of
campaign, trust is the value that would have worked best for donor rivers in
earlier years, using predictions from models that never saw those rivers.
"""
import numpy as np

GRID = np.round(np.arange(0, 1.01, 0.1), 2)


def kge_many(obs, sims):
    """KGE of several simulations [k, day] against one record."""
    ok = np.isfinite(obs)
    o, s = obs[ok].astype(float), sims[:, ok].astype(float)
    if len(o) < 30 or o.std() == 0:
        return np.full(len(sims), np.nan)
    sd = s.std(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.nan_to_num(((s - s.mean(1, keepdims=True)) * (o - o.mean())).mean(1) / (sd * o.std()))
    return 1 - np.sqrt((r - 1) ** 2 + (sd / o.std() - 1) ** 2 + (s.mean(1) / o.mean() - 1) ** 2)


def ratio_family(lstm, multiplier, grid=GRID):
    return lstm[None] * multiplier ** np.asarray(grid)[:, None]


def blend_family(lstm, local, grid=GRID):
    a = np.asarray(grid)[:, None]
    return (1 - a) * lstm[None] + a * local[None]


def choose(gain, group):
    """gain [case, trust], group = catchment of each case. Median over years, then over catchments."""
    per = np.array([np.nanmedian(gain[group == g], 0) for g in np.unique(group)])
    med = np.nanmedian(per, 0)
    return int(np.argmax(med)), med
