"""Out-of-sample classification metrics: rank-based AUC and day-block bootstrap."""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def _check(score: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    s = np.asarray(score, dtype=float)
    t = np.asarray(y).astype(int)
    if s.shape != t.shape or s.ndim != 1:
        raise ValueError("score and y must be 1-d arrays of equal length")
    return s, t


def auc(score: np.ndarray, y: np.ndarray) -> float:
    """Mann-Whitney AUC of `score` for `y` in {0, 1}; tied pairs count one half.

    Assumes no NaN in score. Returns NaN when one class is empty.
    """
    s, t = _check(score, y)
    n1 = int(t.sum())
    n0 = len(t) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)  # average ranks
    return float((r[t == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def coverage(score: np.ndarray) -> float:
    """Share of non-zero scores (documents with at least one selected word)."""
    s = np.asarray(score, dtype=float)
    return float(np.mean(s != 0)) if len(s) else float("nan")


class _WeightedAuc:
    """AUC under non-negative integer document weights, ties by half; reusable across draws."""

    def __init__(self, score: np.ndarray, y: np.ndarray) -> None:
        _, self.g = np.unique(score, return_inverse=True)
        self.k = int(self.g.max()) + 1 if len(self.g) else 0
        self.y = y.astype(float)

    def __call__(self, w: np.ndarray) -> float:
        gp = np.bincount(self.g, weights=w * self.y, minlength=self.k)
        gn = np.bincount(self.g, weights=w * (1 - self.y), minlength=self.k)
        wp, wn = gp.sum(), gn.sum()
        if wp == 0 or wn == 0:
            return float("nan")
        below = np.cumsum(gn) - gn
        return float((gp * (below + 0.5 * gn)).sum() / (wp * wn))


def _day_weights(days: np.ndarray, n_boot: int, seed: int):
    """Yield per-document multiplicity vectors for a day-block bootstrap."""
    uniq, inv = np.unique(days, return_inverse=True)
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        counts = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
        yield counts[inv].astype(float)


def auc_ci_by_day(score: np.ndarray, y: np.ndarray, days: np.ndarray,
                  n_boot: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """(AUC, lo, hi): 95% percentile CI from resampling whole days with replacement.

    Resampling days (not articles) respects the within-day dependence of returns.
    """
    s, t = _check(score, y)
    f = _WeightedAuc(s, t)
    draws = np.array([f(w) for w in _day_weights(np.asarray(days), n_boot, seed)])
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return auc(s, t), float(lo), float(hi)


def auc_diff_test(score_a: np.ndarray, score_b: np.ndarray, y: np.ndarray,
                  days: np.ndarray, n_boot: int = 1000, seed: int = 0) -> dict:
    """Paired day-block bootstrap of AUC_a - AUC_b (same resampled days for both).

    Returns auc_a, auc_b, diff, ci_lo, ci_hi, se, p (two-sided, 2*min tail share,
    floored at 1/(n_boot+1)).
    """
    sa, t = _check(score_a, y)
    sb, _ = _check(score_b, y)
    fa, fb = _WeightedAuc(sa, t), _WeightedAuc(sb, t)
    d = np.array([fa(w) - fb(w) for w in _day_weights(np.asarray(days), n_boot, seed)])
    d = d[~np.isnan(d)]
    p = 2 * min(np.mean(d <= 0), np.mean(d >= 0))
    lo, hi = np.percentile(d, [2.5, 97.5])
    a, b = auc(sa, t), auc(sb, t)
    return {"auc_a": a, "auc_b": b, "diff": a - b, "ci_lo": float(lo), "ci_hi": float(hi),
            "se": float(d.std(ddof=1)), "p": float(min(1.0, max(p, 1 / (len(d) + 1))))}


def within_day_auc(score: np.ndarray, y: np.ndarray, days: np.ndarray, n_boot: int = 1000,
                   seed: int = 0) -> tuple[float, float, float]:
    """AUC over positive-negative pairs from the same day only, with a day-block bootstrap CI.

    Per day d, U_d = (sum of within-day ranks of positives) - n_pos(n_pos+1)/2 (ties average) and
    P_d = n_pos * n_neg; the estimate is sum U_d / sum P_d. This is the ranking accuracy that a
    daily cross-sectional portfolio uses, and it is unaffected by shocks common to a day.
    Bootstrap: days resampled with replacement (multinomial weights). Returns (auc, lo, hi)."""
    import pandas as pd
    score, y = _check(score, y)
    df = pd.DataFrame({"s": score, "y": y, "d": np.asarray(days)})
    df["r"] = df.groupby("d")["s"].rank(method="average")
    g = df.groupby("d")
    npos = g["y"].sum().to_numpy(dtype=float)
    ntot = g["y"].size().to_numpy(dtype=float)
    rpos = df[df["y"] == 1].groupby("d")["r"].sum().reindex(g.size().index, fill_value=0.0).to_numpy()
    U = rpos - npos * (npos + 1) / 2
    P = npos * (ntot - npos)
    est = float(U.sum() / P.sum()) if P.sum() > 0 else float("nan")
    rng = np.random.default_rng(seed)
    W = rng.multinomial(len(U), np.full(len(U), 1.0 / len(U)), size=n_boot).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        boots = (W @ U) / (W @ P)
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return est, float(lo), float(hi)
