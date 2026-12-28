import numpy as np
import pytest

from one_month_gauge import peaks


def test_high_flow_bias():
    o = np.arange(1000.0)
    assert peaks.high_flow_bias(o, o) == 0
    assert peaks.high_flow_bias(o, 0.5 * o) == pytest.approx(-0.5)
    o[3] = np.nan
    assert peaks.high_flow_bias(o, 2 * o) == pytest.approx(1)


def test_yearly_peaks_allow_two_days_but_not_three():
    years = np.repeat([1, 2], 365)
    o = np.ones(730)
    o[100], o[500] = 10, 20
    s = np.ones(730) + np.linspace(0, 0.01, 730)
    s[102], s[503] = 5, 20
    r = peaks.yearly_peaks(o, s, years)
    assert r[0] == pytest.approx([-0.5, 1])
    assert r[1, 0] < -0.9
    assert peaks.yearly_maximum_bias(o, s, years) == pytest.approx([-0.5, 0])  # timing does not matter here


def test_responsive_visits_wait_for_high_water_and_never_look_ahead():
    p = np.zeros(200)
    p[[20, 25, 40, 90]] = 9
    v = peaks.responsive_visits(p, 0, 107, 5)
    assert v.tolist() == [20, 40, 90, 102, 107]  # day 25 is too soon after day 20
    q = p.copy()
    q[60:] = 9  # a different future changes only later visits
    assert peaks.responsive_visits(q, 0, 107, 5)[:2].tolist() == [20, 40]


@pytest.mark.parametrize("seed", range(5))
def test_there_are_always_five_visits_in_season(seed):
    p = np.random.default_rng(seed).gamma(0.3, 5, 300)
    for limit in (0.1, 5, 1e9):
        v = peaks.responsive_visits(p, 10, 117, limit)
        assert len(v) == 5 and v[0] >= 10 and v[-1] <= 117 and (np.diff(v) >= 5).all()
