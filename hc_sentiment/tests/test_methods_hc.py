"""Tests for screen.py and hc.py (synthetic data only)."""
from __future__ import annotations

import numpy as np
import pytest
from scipy import sparse as sp

from hc_sentiment.methods import hc, screen, simulate


def _hand_hc(p, alpha0):
    """Straight-loop HC+ for comparison (no ties)."""
    ps = sorted(p)
    N = len(ps)
    best, arg = -np.inf, None
    for i in range(1, int(np.floor(alpha0 * N)) + 1):
        pi = ps[i - 1]
        if pi < 1.0 / N - 1e-12 or pi >= 1:
            continue
        v = np.sqrt(N) * (i / N - pi) / np.sqrt(pi * (1 - pi))
        if v > best:
            best, arg = v, (pi, i)
    return best, arg


def test_hc_threshold_hand_example():
    p = np.array([0.95, 0.10, 0.9, 0.12, 0.30, 0.55, 0.6, 0.7, 0.8, 0.85])
    thr, hc_max, i_star = hc.hc_threshold(p, alpha0=0.5)
    expected = np.sqrt(10) * (0.2 - 0.12) / np.sqrt(0.12 * 0.88)  # 0.7785 at i=2
    assert thr == pytest.approx(0.12)
    assert hc_max == pytest.approx(expected, rel=1e-9)
    assert i_star == 2


def test_hc_threshold_excludes_below_one_over_n_but_selects_them():
    # p_(1)=1e-6 < 1/N is not a candidate (HC+), yet it lies below the threshold
    p = np.array([1e-6, 0.15, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99])
    thr, hc_max, i_star = hc.hc_threshold(p, alpha0=0.5)
    assert thr == pytest.approx(0.15) and i_star == 2
    assert hc_max == pytest.approx(np.sqrt(10) * (0.2 - 0.15) / np.sqrt(0.15 * 0.85))


def test_hc_threshold_matches_loop_on_random_p():
    rng = np.random.default_rng(1)
    for _ in range(20):
        p = rng.random(300) ** 2
        thr, hc_max, i_star = hc.hc_threshold(p, 0.1)
        best, (p_i, i) = _hand_hc(list(p), 0.1)
        assert hc_max == pytest.approx(best) and thr == pytest.approx(p_i) and i_star == i


def test_hc_threshold_ties_zero_one_and_degenerate():
    p = np.array([0.0, 0.0, 0.3, 0.3, 0.3, 0.7, 1.0, 1.0, 1.0, 1.0])
    thr, hc_max, i_star = hc.hc_threshold(p, alpha0=0.5)
    assert np.isfinite(hc_max) and i_star == int(np.sum(p <= thr))  # tied block never split
    assert hc.hc_threshold(np.array([]), 0.1) == (0.0, 0.0, 0)
    # all p = 1 and all p = 0: no valid candidate, no crash, nothing spurious
    assert hc.hc_threshold(np.ones(50), 0.1)[2] == 0
    thr0, h0, i0 = hc.hc_threshold(np.zeros(50), 0.1)
    assert np.isfinite(thr0) and h0 == 0.0 and i0 == 50
    assert hc.hc_threshold(np.array([np.nan, 0.2, 0.9]), 0.5)[2] >= 0


def test_hc_recovers_planted_words_fdp_and_power():
    rows = []
    for signal, day_effect in [(0.7, 0.0), (0.7, 1.0)]:
        X, y, ret, days, tr = simulate.simulate_corpus(
            20000, 1500, 15, 15, signal, 200, 80, day_effect, seed=3, sentiment_frac=0.2)
        d = hc.fit_hc(X, y, days, calibrate=True)
        S = tr["S"]
        tp = len(np.intersect1d(d.words, S))
        fdp = 1 - tp / max(len(d.words), 1)
        power = tp / len(S)
        rows.append((signal, day_effect, len(d.words), fdp, power))
        assert fdp <= 0.2 and power >= 0.5, rows
        # sign weights agree with planted polarity
        pos = np.isin(d.words, tr["pos_words"])
        planted = np.isin(d.words, S)
        assert np.all(d.weights[planted & pos] == 1) and np.all(d.weights[planted & ~pos] == -1)


def test_naive_z_anticonservative_calibrated_near_normal():
    X, y, ret, days, tr = simulate.simulate_corpus(
        20000, 1500, 15, 15, 0.5, 200, 100, day_effect=1.0, seed=4)
    null = tr["null_words"]
    keep = null[screen.word_stats(X, y).n[null] >= 50]
    z_naive = screen.word_stats(X, y).z[keep]
    z_cal = screen.cluster_calibrated_z(X, y, days)[keep]
    assert z_naive.std() > 2.0 and np.mean(np.abs(z_naive) > 1.96) > 0.3
    assert 0.85 < z_cal.std() < 1.15
    assert abs(np.mean(np.abs(z_cal) > 1.96) - 0.05) < 0.03
    # global demeaning does NOT fix day/vocabulary confounding (documented limitation)
    z_glob = screen.cluster_calibrated_z(X, y, days, demean="global")[keep]
    assert z_glob.std() > 1.3


def test_calibration_is_noop_without_day_structure():
    X, y, ret, days, tr = simulate.simulate_corpus(
        15000, 800, 10, 10, 0.5, 150, 60, day_effect=0.0, seed=5)
    keep = tr["null_words"][screen.word_stats(X, y).n[tr["null_words"]] >= 50]
    z_cal = screen.cluster_calibrated_z(X, y, days)[keep]
    z_naive = screen.word_stats(X, y).z[keep]
    assert z_cal.std() == pytest.approx(1.0, abs=0.12)
    assert z_naive.std() == pytest.approx(1.0, abs=0.12)


def test_monte_carlo_flips_match_exact_sd():
    X, y, ret, days, tr = simulate.simulate_corpus(6000, 300, 6, 6, 0.5, 100, 40, 1.0, seed=6)
    ze = screen.cluster_calibrated_z(X, y, days)
    zm = screen.cluster_calibrated_z(X, y, days, n_perm=600, seed=1, exact=False)
    n = screen.word_stats(X, y).n
    ok = n >= 100
    assert np.corrcoef(ze[ok], zm[ok])[0, 1] > 0.99
    assert np.median(np.abs(zm[ok] / ze[ok])) == pytest.approx(1.0, abs=0.05)


def test_hc_null_is_stochastically_below_signal_hc():
    X, y, ret, days, tr = simulate.simulate_corpus(
        8000, 600, 10, 10, 0.7, 150, 50, 0.5, seed=7, sentiment_frac=0.2)
    null = hc.hc_null(X, y, days, n_perm=40, min_count=20, seed=0)
    obs = hc.fit_hc(X, y, days).hc_max
    assert null.shape == (40,) and obs > null.max()


def test_weights_and_scores():
    X, y, ret, days, tr = simulate.simulate_corpus(8000, 500, 10, 10, 0.7, 150, 50, 0.0, seed=8,
                                                   sentiment_frac=0.2)
    for kind in ("sign", "z", "logodds"):
        d = hc.fit_hc(X, y, days, weight=kind)
        assert d.weight_kind == kind and len(d.weights) == len(d.words) == d.i_star
        s = hc.hc_score(X, d)
        assert s.shape == (X.shape[0],) and np.isfinite(s).all()
    d = hc.fit_hc(X, y, days)
    s = hc.hc_score(X, d)
    assert np.all(np.abs(s) <= 1 + 1e-12)  # sign weights: weighted mean of +-1
    with pytest.raises(ValueError):
        hc.fit_hc(X, y, days, weight="bogus")


def test_edge_no_word_passes_all_zero_rows_single_class():
    X = sp.csr_matrix(np.array([[1, 0, 2], [0, 0, 0], [0, 3, 0], [1, 1, 0]] * 10))
    y = np.array([1, 0, 1, 0] * 10, dtype=np.int8)
    days = np.repeat(np.arange(10), 4)
    d = hc.fit_hc(X, y, days, min_count=10_000)  # nothing testable
    assert len(d.words) == 0 and d.n_tested == 0
    assert np.all(hc.hc_score(X, d) == 0.0)
    d2 = hc.fit_hc(X, y, days, min_count=1)
    s = hc.hc_score(X, d2)
    assert np.all(s[1::4] == 0.0)  # all-zero rows score exactly 0
    with pytest.raises(ValueError):
        hc.fit_hc(X, np.ones(40, dtype=np.int8), days)
    with pytest.raises(ValueError):
        screen.word_stats(X, np.zeros(40, dtype=np.int8))


def test_calibrated_without_days_warns_and_runs(caplog):
    X, y, *_ = simulate.simulate_corpus(2000, 100, 3, 3, 0.7, 100, 10, 0.0, seed=9)
    d = hc.fit_hc(X, y, None, min_count=5)
    assert d.n_tested > 0


def test_methods_pool_stats_equals_stacked_and_logodds_sign_follows_z():
    import numpy as np
    from scipy import sparse as sp
    from hc_sentiment.methods import hc as hcm, screen
    rng = np.random.default_rng(0)
    A = sp.random(300, 40, density=0.2, random_state=1, format="csr", data_rvs=lambda n: rng.integers(1, 4, n))
    B = sp.random(200, 40, density=0.2, random_state=2, format="csr", data_rvs=lambda n: rng.integers(1, 4, n))
    ya, yb = rng.integers(0, 2, 300).astype(np.int8), rng.integers(0, 2, 200).astype(np.int8)
    pooled = screen.pool_stats(screen.word_stats(A, ya), screen.word_stats(B, yb), 300, 200)
    full = screen.word_stats(sp.vstack([A, B]).tocsr(), np.concatenate([ya, yb]))
    for f in ("k", "n", "f", "z", "p"):
        assert np.allclose(getattr(pooled, f), getattr(full, f))
    assert np.isclose(pooled.base_rate, full.base_rate)
    d = hcm.fit_hc_all(A, ya, days=rng.integers(0, 30, 300), min_count=5)
    for w in ("sign", "z", "logodds"):
        assert np.array_equal(d[w].words, d["sign"].words)
    assert np.all(np.sign(d["logodds"].weights) == d["sign"].weights)
