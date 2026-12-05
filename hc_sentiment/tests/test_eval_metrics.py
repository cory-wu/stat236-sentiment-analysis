import numpy as np
from sklearn.metrics import roc_auc_score

from hc_sentiment.evaluation.metrics import auc, auc_ci_by_day, auc_diff_test, coverage


def _data(seed=0, n=600):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    s = np.round(rng.normal(size=n) + 0.5 * y, 1)  # many ties
    days = rng.integers(0, 60, n)
    return s, y, days


def test_auc_matches_sklearn_with_ties():
    s, y, _ = _data()
    assert abs(auc(s, y) - roc_auc_score(y, s)) < 1e-12


def test_auc_extremes_and_constant():
    y = np.array([0, 0, 1, 1])
    assert auc(np.array([1, 2, 3, 4.0]), y) == 1.0
    assert auc(np.array([4, 3, 2, 1.0]), y) == 0.0
    assert auc(np.zeros(4), y) == 0.5
    assert np.isnan(auc(np.ones(3), np.ones(3, dtype=int)))


def test_coverage():
    assert coverage(np.array([0.0, 0.0, 1.0, -2.0])) == 0.5


def test_ci_contains_estimate_and_weighted_auc_consistent():
    s, y, d = _data()
    a, lo, hi = auc_ci_by_day(s, y, d, n_boot=300, seed=1)
    assert lo < a < hi and 0 < hi - lo < 0.2
    # one draw with all-ones weights equals plain AUC
    from hc_sentiment.evaluation.metrics import _WeightedAuc
    assert abs(_WeightedAuc(s, y)(np.ones(len(s))) - a) < 1e-12


def test_diff_test_detects_and_not():
    s, y, d = _data(2, 3000)
    rng = np.random.default_rng(5)
    noise = rng.normal(size=len(y))
    r = auc_diff_test(s, noise, y, d, n_boot=300, seed=0)
    assert r["diff"] > 0.1 and r["p"] < 0.05 and r["ci_lo"] > 0
    same = auc_diff_test(s, s, y, d, n_boot=50, seed=0)
    assert same["diff"] == 0 and same["p"] == 1.0


def test_eval_within_day_auc_ignores_day_shocks():
    import numpy as np
    from hc_sentiment.evaluation.metrics import auc, within_day_auc
    rng = np.random.default_rng(0)
    days = np.repeat(np.arange(200), 20)
    shock = rng.normal(size=200)[days] * 3
    y = (shock + rng.normal(size=len(days)) > 0).astype(np.int8)
    score_day = shock                                  # knows only the day: useless within days
    est, lo, hi = within_day_auc(score_day, y, days, n_boot=200)
    assert auc(score_day, y) > 0.8 and abs(est - 0.5) < 1e-9
    perfect = y + 0.0
    assert within_day_auc(perfect, y, days, n_boot=50)[0] == 1.0
