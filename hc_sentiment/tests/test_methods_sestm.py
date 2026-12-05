"""Tests for sestm.py, hybrid.py, lm.py and simulate.py (synthetic data only)."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from scipy import sparse as sp
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from hc_sentiment.methods import hc, hybrid, lm, screen, sestm, simulate


def _sim(n, noise=0.0, seed=2, **kw):
    return simulate.simulate_corpus(n, 400, 12, 12, 0.7, 150, 40, 0.0, seed=seed,
                                    sentiment_frac=0.3, noise=noise, **kw)


def _l1(m, tr):
    S = tr["S"]
    return np.abs(m.O_pos - tr["O_pos"][S]).sum() + np.abs(m.O_neg - tr["O_neg"][S]).sum()


def test_sestm_recovers_topics_error_falls_with_n():
    errs = []
    for n in (1000, 8000, 40000):
        X, y, ret, days, tr = _sim(n)
        m = sestm.sestm_fit(X, y, ret, tr["S"], lam=1.0)
        assert m.O_pos.sum() == pytest.approx(1) and m.O_neg.sum() == pytest.approx(1)
        errs.append(_l1(m, tr))
    assert errs[0] > errs[1] > errs[2] and errs[2] < 0.5 * errs[0]
    pos_idx = np.searchsorted(tr["S"], tr["pos_words"])
    assert np.all(m.O_pos[pos_idx] > m.O_neg[pos_idx])


def test_sestm_scores_track_true_p():
    X, y, ret, days, tr = _sim(12000)
    m = sestm.sestm_fit(X[:9000], y[:9000], ret[:9000], tr["S"], lam=1.0)
    sc = sestm.sestm_score(X[9000:], m)
    assert spearmanr(sc, tr["p"][9000:])[0] > 0.85
    assert np.all(np.abs(sc) < 0.5)


def test_vectorised_scoring_matches_brute_force_grid():
    X, y, ret, days, tr = _sim(4000, noise=0.5)
    m = sestm.sestm_fit(X, y, ret, tr["S"], lam=3.0)
    sc = sestm.sestm_score(X[:25], m)
    XS = X[:25][:, tr["S"]].toarray().astype(float)
    grid = np.linspace(0.0005, 0.9995, 4000)
    for i in range(25):
        s = XS[i].sum()
        if s == 0:
            assert sc[i] == 0.0
            continue
        h = XS[i] / s
        mix = grid[:, None] * m.O_pos[None] + (1 - grid[:, None]) * m.O_neg[None]
        with np.errstate(divide="ignore", invalid="ignore"):
            obj = np.where(h > 0, h * np.log(mix), 0).sum(1) + m.lam * np.log(grid * (1 - grid))
        assert sc[i] + 0.5 == pytest.approx(grid[np.argmax(obj)], abs=2e-3)


def test_penalty_shrinks_towards_neutral():
    X, y, ret, days, tr = _sim(6000, noise=0.5)
    m = sestm.sestm_fit(X, y, ret, tr["S"], lam=0.5)
    lo = np.abs(sestm.sestm_score(X[:500], m)).mean()
    hi = np.abs(sestm.sestm_score(X[:500], replace(m, lam=50.0))).mean()
    assert hi < lo


def test_sestm_edge_cases():
    X, y, ret, days, tr = _sim(3000, noise=0.5)
    m = sestm.sestm_fit(X, y, ret, tr["S"], lam=1.0)
    Xz = sp.vstack([X[:5], sp.csr_matrix((3, X.shape[1]), dtype=np.int32)], format="csr")
    s = sestm.sestm_score(Xz, m)
    assert np.all(s[5:] == 0.0)
    assert np.all(sestm.sestm_score(sp.csr_matrix((4, X.shape[1])), m) == 0.0)
    neutral = tr["null_words"][:3]
    Xn = sp.csr_matrix((np.ones(3), (np.arange(3), neutral)), shape=(3, X.shape[1]))
    assert np.all(sestm.sestm_score(Xn, m) == 0.0)
    with pytest.raises(ValueError):
        sestm.sestm_fit(X, y, ret, np.array([], dtype=int))
    stats = screen.word_stats(X, y)
    assert len(sestm.sestm_screen(stats, 0.9, 0.9, 10)) == 0  # no word passes
    with pytest.raises(ValueError):
        screen.word_stats(X, np.zeros(X.shape[0], dtype=np.int8))


def test_sestm_screen_thresholds():
    X, y, ret, days, tr = _sim(8000, noise=0.5)
    st = screen.word_stats(X, y)
    sel = sestm.sestm_screen(st, 0.05, 0.05, 100)
    assert np.all(st.n[sel] >= 100)
    assert np.all((st.f[sel] >= st.base_rate + 0.05) | (st.f[sel] <= st.base_rate - 0.05))
    ap, am = sestm.alphas_for_top(st, 100, 8)
    assert len(sestm.sestm_screen(st, ap, am, 100)) >= 8


@pytest.mark.slow
def test_sestm_tune_returns_table_and_refit_model():
    X, y, ret, days, tr = _sim(12000, noise=0.5)
    grid = dict(n_each=(6, 12), kappa_q=(0.3, 0.6), lam=(1.0, 5.0))
    m, tab = sestm.sestm_tune(X[:6000], y[:6000], ret[:6000], X[6000:9000], y[6000:9000],
                              grid, ret_va=ret[6000:9000])
    assert len(tab) == 8 and {"l1", "auc", "n_words", "lam"} <= set(tab.columns)
    assert tab["l1"].iloc[0] == tab["l1"].min()
    assert len(m.words) > 0 and m.lam in (1.0, 5.0)
    assert roc_auc_score(y[9000:], sestm.sestm_score(X[9000:], m)) > 0.55
    m2, tab2 = sestm.sestm_tune(X[:6000], y[:6000], ret[:6000], X[6000:9000], y[6000:9000],
                                grid, criterion="auc")
    assert tab2["auc"].iloc[0] == tab2["auc"].max()


def test_hybrids():
    X, y, ret, days, tr = _sim(10000, noise=0.5)
    d = hc.fit_hc(X, y, days, min_count=20)
    m = hybrid.hc_words_sestm_scorer(X, y, ret, d, lam=2.0)
    assert np.array_equal(m.words, d.words) and m.lam == 2.0
    st = screen.word_stats(X, y)
    sm = sestm.sestm_fit(X, y, ret, sestm.sestm_screen(st, 0.04, 0.04, 100), lam=1.0)
    cd = hybrid.sestm_words_count_scorer(sm, st)
    assert np.array_equal(cd.words, sm.words) and set(np.unique(cd.weights)) <= {-1.0, 0.0, 1.0}
    assert hc.hc_score(X, cd).shape == (X.shape[0],)


def test_lm_toy_vocabulary():
    vocab = {"gain": 0, "loss": 1, "profit": 2, "the": 3, "weak": 4}
    pos, neg = frozenset({"gain", "profit", "absent"}), frozenset({"loss", "weak"})
    X = sp.csr_matrix(np.array([[2, 0, 1, 5, 0], [0, 1, 0, 3, 1], [0, 0, 0, 0, 0], [1, 1, 0, 0, 0]]))
    dl = np.array([10, 5, 0, 2])
    assert lm.lm_score(X, vocab, pos, neg, dl) == pytest.approx([0.3, -0.4, 0.0, 0.0])


def test_lm_wordlists_reads_csv(tmp_path):
    f = tmp_path / "lm.csv"
    f.write_text("Word,Negative,Positive,Other\nABANDON,2009,0,0\nGAIN,0,2009,0\nTHE,0,0,0\n")
    pos, neg = lm.lm_wordlists(f)
    assert pos == {"gain"} and neg == {"abandon"}


def test_simulate_is_seeded_and_well_formed():
    a = simulate.simulate_corpus(500, 100, 5, 5, 0.5, 50, 10, 0.5, seed=1)
    b = simulate.simulate_corpus(500, 100, 5, 5, 0.5, 50, 10, 0.5, seed=1)
    assert (a[0] != b[0]).nnz == 0 and np.array_equal(a[1], b[1])
    X, y, ret, days, tr = a
    assert X.shape == (500, 100) and X.sum(axis=1).min() == 50
    assert set(np.unique(y)) <= {0, 1} and days.max() < 10 and len(tr["S"]) == 10


def test_within_day_auc_point_ignores_cross_day_pairs():
    import numpy as np

    from hc_sentiment.methods.sestm import within_day_auc_point
    # day 0: perfectly ranked; day 1: perfectly ranked; pooled ranking would be wrong across days
    s = np.array([10.0, 11.0, 0.0, 1.0])
    y = np.array([0, 1, 0, 1])
    d = np.array([0, 0, 1, 1])
    assert within_day_auc_point(s, y, d) == 1.0
    assert within_day_auc_point(np.zeros(4), y, d) == 0.5
