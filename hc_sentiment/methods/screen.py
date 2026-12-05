"""Per-word association statistics shared by HC and SESTM.

All functions work on a csr count matrix without densifying it.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from scipy import sparse as sp
from scipy.stats import norm

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class WordStats:
    """Per-word statistics. n_j = docs containing word j; k_j = those with y=1;
    f_j = k_j / n_j; z_j = (k_j - n_j pi)/sqrt(n_j pi (1-pi)); p_j two-sided normal."""
    k: np.ndarray
    n: np.ndarray
    f: np.ndarray
    z: np.ndarray
    p: np.ndarray
    base_rate: float


def indicator(X: sp.spmatrix) -> sp.csr_matrix:
    """Occurrence indicator (X > 0) as float32 csr, sharing index arrays with X."""
    X = sp.csr_matrix(X)
    data = (X.data > 0).astype(np.float32)
    return sp.csr_matrix((data, X.indices, X.indptr), shape=X.shape, copy=False)


def _check_labels(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y)
    if y.ndim != 1 or not np.isin(y, (0, 1)).all():
        raise ValueError("y must be a 1-d array of 0/1")
    if y.min() == y.max():
        raise ValueError("y has a single class; word statistics are undefined")
    return y


def two_sided_p(z: np.ndarray) -> np.ndarray:
    """Two-sided normal p-values, floored at 1e-300 so p is never exactly 0."""
    return np.maximum(2.0 * norm.sf(np.abs(z)), 1e-300)


def word_stats(X: sp.spmatrix, y: np.ndarray) -> WordStats:
    """Occurrence-indicator statistics (SESTM's f_j^* variant, Ke-Kelly-Xiu eq. 7).

    Assumes rows of X are documents and len(y) == X.shape[0].
    """
    y = _check_labels(y)
    if len(y) != X.shape[0]:
        raise ValueError("X and y have different numbers of rows")
    B = indicator(X)
    Bt = B.T
    n = np.asarray(Bt @ np.ones(len(y), dtype=np.float32), dtype=np.float64).ravel()
    k = np.asarray(Bt @ y.astype(np.float32), dtype=np.float64).ravel()
    pi = float(y.mean())
    with np.errstate(divide="ignore", invalid="ignore"):
        f = np.where(n > 0, k / n, pi)
        z = np.where(n > 0, (k - n * pi) / np.sqrt(n * pi * (1 - pi)), 0.0)
    return WordStats(k=k, n=n, f=f, z=z, p=two_sided_p(z), base_rate=pi)


def pool_stats(a: WordStats, b: WordStats, n_docs_a: int, n_docs_b: int) -> WordStats:
    """WordStats of the union of two disjoint document sets, from their counts alone (avoids
    stacking the two matrices; added by the main session for memory at full scale)."""
    k, n = a.k + b.k, a.n + b.n
    pi = (a.base_rate * n_docs_a + b.base_rate * n_docs_b) / (n_docs_a + n_docs_b)
    with np.errstate(divide="ignore", invalid="ignore"):
        f = np.where(n > 0, k / n, pi)
        z = np.where(n > 0, (k - n * pi) / np.sqrt(n * pi * (1 - pi)), 0.0)
    return WordStats(k=k, n=n, f=f, z=z, p=two_sided_p(z), base_rate=float(pi))


def _day_index(days: np.ndarray, n: int) -> tuple[np.ndarray, int]:
    days = np.asarray(days)
    if len(days) != n:
        raise ValueError("days must have one entry per row of X")
    _, inv = np.unique(days, return_inverse=True)
    return inv.astype(np.int64), int(inv.max()) + 1


def _centred_signs(y: np.ndarray, inv: np.ndarray, n_days: int, demean: str) -> np.ndarray:
    s = 2.0 * y - 1.0
    if demean == "global":
        return s - s.mean()
    if demean == "day":
        cnt = np.bincount(inv, minlength=n_days)
        return s - (np.bincount(inv, weights=s, minlength=n_days) / np.maximum(cnt, 1))[inv]
    raise ValueError("demean must be 'day' or 'global'")


def day_word_sums(X: sp.spmatrix, y: np.ndarray, days: np.ndarray, demean: str = "day",
                  block_docs: int = 200_000) -> sp.csr_matrix:
    """A[d, j] = sum over docs i on day d containing word j of r_i, with r_i = s_i - mean(s)
    (demean="global") or r_i = s_i - mean of s over day d (demean="day"), s = 2y-1.

    Returns a (n_days x V) float64 csr. Built block by block over whole days so memory
    stays bounded and no float64 copy of X is ever made.
    """
    y = _check_labels(y)
    X = sp.csr_matrix(X)
    n = X.shape[0]
    inv, n_days = _day_index(days, n)
    r = _centred_signs(y, inv, n_days, demean)
    order = np.argsort(inv, kind="stable")
    counts = np.bincount(inv, minlength=n_days)
    ends = np.cumsum(counts)
    blocks, start_doc, first_day = [], 0, 0
    while first_day < n_days:
        last_day = int(np.searchsorted(ends, start_doc + block_docs, side="right"))
        last_day = max(last_day, first_day + 1)
        end_doc = int(ends[last_day - 1])
        idx = order[start_doc:end_doc]
        Bb = indicator(X[idx]).astype(np.float64)
        local = inv[idx] - first_day
        G = sp.csr_matrix((r[idx], (local, np.arange(len(idx)))), shape=(last_day - first_day, len(idx)))
        blocks.append((G @ Bb).tocsr())
        start_doc, first_day = end_doc, last_day
    return sp.vstack(blocks, format="csr")


def cluster_calibrated_z(X: sp.spmatrix, y: np.ndarray, days: np.ndarray,
                         n_perm: int = 200, seed: int = 0, exact: bool = True,
                         demean: str = "day") -> np.ndarray:
    """Per-word z calibrated by day-level sign flips of demeaned signs.

    Randomisation: draw e_d in {+1,-1} per day, replace r_i = s_i - s_bar by e_{day(i)} r_i for all
    documents of that day, recompute the word statistic T_j = sum_i 1[x_ij>0] r_i. Return
    z_j / sd_perm(z_j), i.e. T_j / sd_perm(T_j).

    Null: conditional on which words appear in which documents (and on the day), word occurrence
    carries no information about a document's label beyond what its day carries. Day shocks may
    move all labels of a day together and may be correlated with which words appear that day.
    demean="day" (default) subtracts each day's own mean sign, which removes the day shock (and
    its correlation with word choice) from the statistic, so E[T_j] = 0 under that null even when
    days are confounded with vocabulary. demean="global" subtracts only the overall mean; it is
    valid only if day shocks are unrelated to vocabulary (then it keeps between-day information)
    and is otherwise anti-conservative, like the naive z.
    Validity of the flips: the demeaned day vectors (r_i)_{i in day} are independent across days
    with mean zero given the words, and a day's documents are flipped jointly, so arbitrary
    within-day dependence (shared news, sector moves) is preserved; this is a score (wild cluster)
    bootstrap with Rademacher weights (Cameron-Gelbach-Miller 2008). The flip distribution of T_j
    is exact when the day vectors are symmetric about 0 and otherwise matches the first two moments
    (Var = sum_d A_dj^2, the cluster-robust sandwich variance), which is what the z-test needs.
    Days with one document contribute nothing under demean="day".

    exact=True (default) uses the exact randomisation variance Var(T_j) = sum_d A_dj^2, which is the
    n_perm -> infinity limit; exact=False draws n_perm Monte-Carlo flips (seeded).
    Words whose randomisation sd is 0 get z = 0.
    """
    A = day_word_sums(X, y, days, demean)
    T = np.asarray(A.sum(axis=0)).ravel()
    if exact:
        sd = np.sqrt(np.asarray(A.multiply(A).sum(axis=0)).ravel())
    else:
        Tp = flip_statistics(A, n_perm, np.random.default_rng(seed))
        sd = Tp.std(axis=0, ddof=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(sd > 0, T / sd, 0.0)


def flip_statistics(A: sp.csr_matrix, n_perm: int, rng: np.random.Generator,
                    chunk: int = 100) -> np.ndarray:
    """n_perm x V matrix of T_j under independent day sign flips, from day sums A (days x V)."""
    n_days = A.shape[0]
    At = A.T.tocsr()
    out = np.empty((n_perm, A.shape[1]), dtype=np.float64)
    for s in range(0, n_perm, chunk):
        m = min(chunk, n_perm - s)
        E = rng.choice([-1.0, 1.0], size=(n_days, m))
        out[s:s + m] = (At @ E).T
    return out
