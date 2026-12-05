"""Higher Criticism dictionary: SESTM's per-word screen with an HC cutoff, then a weighted count.

References: Donoho & Jin (2004, Ann. Statist.) for HC and HC+; Donoho & Jin (2008, PNAS) for HC
thresholding of feature scores and the sign-weight classifier sum_{j in S} sign(z_j) x_j.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from scipy import sparse as sp

from hc_sentiment.methods import screen

log = logging.getLogger(__name__)
WEIGHT_KINDS = ("sign", "z", "logodds")


@dataclass(frozen=True)
class HCDictionary:
    """Selected words (column ids), their weights, and HC diagnostics."""
    words: np.ndarray
    weights: np.ndarray
    threshold_p: float
    hc_max: float
    i_star: int
    n_tested: int
    weight_kind: str


def hc_threshold(p: np.ndarray, alpha0: float = 0.10) -> tuple[float, float, int]:
    """Donoho-Jin HC+ threshold.

    HC(i) = sqrt(N) (i/N - p_(i)) / sqrt(p_(i)(1 - p_(i))) over i <= alpha0*N with p_(i) >= 1/N
    (the "+" restriction). Returns (threshold p, HC max, i*) where threshold = p_(i_hat) and
    i* = number of p-values <= threshold (all words tied at the threshold are included).

    Ties: HC is only evaluated at the last index of each tied block, where i/N is largest, so a
    block is never split. p-values are clipped to [0, 1]; p = 0 and p = 1 are never candidates
    (p=0 < 1/N; p=1 has zero variance) but p = 0 values are always below any threshold, hence
    selected. If no index qualifies (e.g. N tiny, or every one of the first alpha0*N p-values is
    below 1/N) the fallback is threshold = 1/N with hc_max = 0.0; if nothing is <= 1/N then i* = 0.
    Empty input returns (0.0, 0.0, 0).
    """
    p = np.asarray(p, dtype=np.float64)
    p = p[~np.isnan(p)]
    N = len(p)
    if N == 0:
        return 0.0, 0.0, 0
    ps = np.sort(np.clip(p, 0.0, 1.0))
    i = np.arange(1, N + 1, dtype=np.float64)
    last_of_tie = np.append(ps[1:] != ps[:-1], True)
    ok = (last_of_tie & (ps >= 1.0 / N - 1e-12) & (ps < 1.0)
          & (i <= np.floor(alpha0 * N + 1e-9)))
    if not ok.any():
        thr = 1.0 / N
        return thr, 0.0, int(np.searchsorted(ps, thr, side="right"))
    hc = np.full(N, -np.inf)
    pk = ps[ok]
    hc[ok] = np.sqrt(N) * (i[ok] / N - pk) / np.sqrt(pk * (1.0 - pk))
    j = int(np.argmax(hc))
    thr = float(ps[j])
    return thr, float(hc[j]), int(np.searchsorted(ps, thr, side="right"))


def _weights(kind: str, z: np.ndarray, stats: screen.WordStats, idx: np.ndarray) -> np.ndarray:
    if kind == "sign":
        return np.sign(z[idx])
    if kind == "z":
        return z[idx].astype(np.float64)
    k, n = stats.k[idx], stats.n[idx]
    pi = stats.base_rate
    lo = np.log((k + 0.5) / (n - k + 0.5)) - np.log(pi / (1.0 - pi))
    # Magnitude from the pooled log-odds, sign from the (calibrated) selection statistic, so a word
    # selected as positive within days never gets a negative weight (review finding, 2026-12-02).
    return np.sign(z[idx]) * np.abs(lo)


def _test_statistics(X, y, days, min_count, calibrate, demean):
    stats = screen.word_stats(X, y)
    tested = stats.n >= min_count
    if calibrate:
        if days is None:
            log.warning("calibrate=True without days: every document is its own cluster")
            days = np.arange(X.shape[0])
        z = screen.cluster_calibrated_z(X, y, days, demean=demean)
    else:
        z = stats.z
    return stats, tested, z


def fit_hc(X: sp.spmatrix, y: np.ndarray, days: np.ndarray | None = None, min_count: int = 20,
           weight: str = "sign", calibrate: bool = True, alpha0: float = 0.10,
           seed: int = 0, demean: str = "day") -> HCDictionary:
    """Fit the HC dictionary. Words with n_j < min_count are not tested (and not counted in N).

    calibrate=True converts day-cluster calibrated z (see screen.cluster_calibrated_z) to
    two-sided normal p-values; otherwise the naive binomial z is used. ``seed`` is accepted for
    interface stability (the default calibration is exact and deterministic).
    """
    if weight not in WEIGHT_KINDS:
        raise ValueError(f"weight must be one of {WEIGHT_KINDS}")
    return fit_hc_all(X, y, days, min_count, (weight,), calibrate, alpha0, demean)[weight]


def fit_hc_all(X: sp.spmatrix, y: np.ndarray, days: np.ndarray | None = None, min_count: int = 20,
               weights: tuple[str, ...] = WEIGHT_KINDS, calibrate: bool = True, alpha0: float = 0.10,
               demean: str = "day") -> dict[str, HCDictionary]:
    """fit_hc for several weight kinds, computing the test statistics once (they do not depend
    on the weights; the calibration pass over X is the expensive step)."""
    stats, tested, z = _test_statistics(X, y, days, min_count, calibrate, demean)
    ids = np.flatnonzero(tested)
    p = screen.two_sided_p(z[ids])
    thr, hc_max, i_star = hc_threshold(p, alpha0)
    sel = ids[p <= thr] if i_star > 0 else ids[:0]
    return {w: HCDictionary(words=sel, weights=_weights(w, z, stats, sel), threshold_p=thr,
                            hc_max=hc_max, i_star=int(len(sel)), n_tested=int(len(ids)), weight_kind=w)
            for w in weights}


def hc_score(X: sp.spmatrix, d: HCDictionary) -> np.ndarray:
    """sum_j w_j x_ij / sum_{j in S} x_ij; exactly 0.0 where no selected word occurs."""
    X = sp.csr_matrix(X)
    w = np.zeros(X.shape[1])
    ind = np.zeros(X.shape[1])
    w[d.words] = d.weights
    ind[d.words] = 1.0
    num = np.asarray(X @ w).ravel()
    den = np.asarray(X @ ind).ravel()
    out = np.zeros(X.shape[0])
    np.divide(num, den, out=out, where=den > 0)
    return out


def hc_null(X: sp.spmatrix, y: np.ndarray, days: np.ndarray, n_perm: int = 200,
            min_count: int = 20, alpha0: float = 0.10, seed: int = 0,
            demean: str = "day") -> np.ndarray:
    """HC+ maximum under day-level sign flips (null distribution for the detection test).

    Each flip draws e_d = +/-1 per day, recomputes T_j, divides by the exact randomisation sd,
    converts to normal p-values and takes HC+ over the tested words. Compare the observed
    ``HCDictionary.hc_max`` (calibrated) with the returned array.
    """
    stats = screen.word_stats(X, y)
    ids = np.flatnonzero(stats.n >= min_count)
    A = screen.day_word_sums(X, y, days, demean)
    sd = np.sqrt(np.asarray(A.multiply(A).sum(axis=0)).ravel())[ids]
    ok = sd > 0
    Tp = screen.flip_statistics(A[:, ids], n_perm, np.random.default_rng(seed))
    out = np.empty(n_perm)
    for b in range(n_perm):
        z = np.where(ok, Tp[b] / np.where(ok, sd, 1.0), 0.0)
        out[b] = hc_threshold(screen.two_sided_p(z), alpha0)[1]
    return out
