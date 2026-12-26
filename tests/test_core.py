import numpy as np
import pytest

from one_month_gauge import config as C
from one_month_gauge import correct, data, gr4j, lstm, score


def test_runoff_units():
    # 1 mm over 86.4 km2 in one day is 1 m3/s
    assert data.runoff_mm(1.0, 86.4) == pytest.approx(1.0)


def test_impossible_flow_flags_only_flow_without_rain():
    p = np.array([[0, 0, 0, 100, 0, 0.0]])
    q = np.array([[0, 90, 1, 60, 60, 60.0]])
    assert data.impossible_flow(q, p).tolist() == [[False, True, False, False, False, False]]


def test_kge_known_values():
    o = np.abs(np.random.default_rng(0).normal(size=500)) + 0.1
    assert score.kge(o, o) == pytest.approx(1)
    assert score.kge(o, np.full(500, o.mean())) == pytest.approx(1 - np.sqrt(2))  # the -0.41 benchmark
    assert score.nse(o, np.full(500, o.mean())) == pytest.approx(0)
    assert score.kge(o, 2 * o) == pytest.approx(1 - np.sqrt(2))


def test_bootstrap_resamples_whole_systems():
    # one river system holds every value: the interval cannot shrink with more copies
    v = np.r_[np.zeros(50), np.ones(50)]
    g = np.r_[np.zeros(50), np.ones(50)]
    _, lo, hi = score.boot_median(v, g, 500)
    assert (lo, hi) == (0, 1)


def test_gr4j_conserves_water():
    rng = np.random.default_rng(1)
    p = rng.gamma(0.3, 20, 20000) * (rng.random(20000) < 0.4)
    q = gr4j.simulate(p, np.zeros(20000), 300.0, 0.0, 60.0, 1.7)
    assert q.sum() / p.sum() == pytest.approx(1, abs=0.01)  # no evaporation, no exchange
    q2 = gr4j.simulate(p, np.full(20000, 4.0), 300.0, 0.0, 60.0, 1.7)
    assert 0 < q2.sum() < q.sum()


def test_gr4j_unit_hydrograph_delays_peak():
    p = np.zeros(60)
    p[10] = 200
    e = np.zeros(60)
    fast, slow = gr4j.simulate(p, e, 100, 0, 5, 0.6), gr4j.simulate(p, e, 100, 0, 5, 5.0)
    assert slow.argmax() > fast.argmax() >= 10


def synthetic(n=60, days=4000, seed=0):
    rng = np.random.default_rng(seed)
    pred = np.exp(np.cumsum(rng.normal(0, 0.1, (n, days)), 1) * 0.3 + rng.normal(0, 1, (n, 1)))
    F = correct.features(pred)
    W = np.array([1.0, 0, 0]) + rng.normal(0, [0.3, 0.05, 0.1], (n, 3))
    e = np.zeros((n, days))
    sd = 0.2 * F[:, 0, 2]
    for t in range(1, days):
        e[:, t] = 0.9 * e[:, t - 1] + rng.normal(0, sd * np.sqrt(1 - 0.81))
    s = np.maximum(np.einsum("bti,bi->bt", F, W) + e, 0)
    return pred, s**2, W


def test_prior_recovers_error_correlation():
    pred, q, _ = synthetic()
    pr = correct.fit_prior(pred, q, np.ones(4000, bool))
    assert pr.rho == pytest.approx(0.9, abs=0.03)
    assert pr.sd == pytest.approx(0.2, abs=0.04)
    assert pr.mean[0] == pytest.approx(1, abs=0.15)


def test_update_helps_and_no_data_changes_nothing():
    pred, q, W = synthetic()
    pr = correct.fit_prior(pred[:40], q[:40], np.ones(4000, bool))
    F = correct.features(pred)
    assert np.allclose(correct.update(pr, F[50], q[50], np.array([], int))[0], pr.mean)
    err = lambda w, b: np.sqrt(np.mean((F[b] @ w - F[b] @ W[b]) ** 2)) / F[b, 0, 2]
    before = np.median([err(pr.mean, b) for b in range(40, 60)])
    month = np.median([err(correct.update(pr, F[b], q[b], np.arange(1000, 1030))[0], b) for b in range(40, 60)])
    year = np.median([err(correct.update(pr, F[b], q[b], np.arange(1000, 1365))[0], b) for b in range(40, 60)])
    assert year < month < before


def test_spread_out_days_carry_more_information():
    pred, q, _ = synthetic()
    pr = correct.fit_prior(pred, q, np.ones(4000, bool))
    F = correct.features(pred)[0]
    _, run = correct.update(pr, F, q[0], np.arange(1000, 1010))
    _, spread = correct.update(pr, F, q[0], np.arange(1000, 1100, 10))
    assert F[1000] @ spread @ F[1000] < F[1000] @ run @ F[1000]


def test_folds_never_split_a_river_system_and_periods_do_not_overlap():
    assert set(C.FOLDS.values()) == set(range(C.N_FOLDS))
    assert C.TRAIN[1] < C.CAMPAIGN[0] < C.CAMPAIGN[1] < C.TEST[0]
    flow_based = {"q_mean", "runoff_ratio", "flow_availability", "reservoir_index", "baseflow_index"}
    assert not flow_based & set(C.STATICS)


def test_training_ignores_target_rivers_and_later_years():
    """Corrupting everything the model must not see leaves it unchanged; changing a donor does not."""
    rng = np.random.default_rng(0)
    q = rng.gamma(1, 1, (12, 1300)).astype(np.float32)
    z = rng.normal(size=(12, 1300, 3)).astype(np.float32)
    days = np.zeros(1300, bool)
    days[270 : 270 + 740] = True
    donors = np.arange(10)

    def weights(flow):
        net = lstm.train(z, flow, donors, days, 0, epochs=1, hidden=4)
        return np.concatenate([p.detach().numpy().ravel() for p in net.parameters()])

    a = weights(q)
    hidden = q.copy()
    hidden[10:] = 1e3
    hidden[:, ~days] = 1e3
    assert (weights(hidden) == a).all()
    donor = q.copy()
    donor[0] *= 2
    assert not (weights(donor) == a).all()


def test_trust_families_and_kge_many_agree_with_the_plain_score():
    from one_month_gauge import trust

    rng = np.random.default_rng(0)
    o, p, g = rng.gamma(1, 1, (3, 400))
    fam = trust.ratio_family(p, 2.0)
    assert np.allclose(fam[0], p) and np.allclose(fam[-1], 2 * p)
    assert np.allclose(trust.blend_family(p, g)[-1], g)
    o[5] = np.nan
    assert np.allclose(trust.kge_many(o, fam), [score.kge(o, f) for f in fam])


def test_trust_is_low_when_campaigns_mislead_and_high_when_they_do_not():
    from one_month_gauge import trust

    rng = np.random.default_rng(1)

    def best(noise):
        gain, grp = [], []
        for b in range(60):
            o = rng.gamma(1, 1, 500)
            bias = np.exp(rng.normal(0, 0.5))
            p = o / bias
            fam = trust.ratio_family(p, bias * np.exp(rng.normal(0, noise)))
            k = trust.kge_many(o, fam)
            gain.append(k - k[0]), grp.append(b)
        return trust.GRID[trust.choose(np.array(gain), np.array(grp))[0]]

    assert best(0.05) >= 0.8
    assert best(2.0) <= 0.3
