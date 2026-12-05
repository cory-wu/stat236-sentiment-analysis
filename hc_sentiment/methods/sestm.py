"""SESTM (Ke, Kelly & Xiu, "Predicting Returns with Text Data"): screen, topics, penalised scoring."""
from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy import sparse as sp
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from hc_sentiment.methods import screen

log = logging.getLogger(__name__)
_EPS = 1e-12


@dataclass(frozen=True)
class SESTMModel:
    """Selected words (column ids) with positive/negative topic vectors (each sums to 1)."""
    words: np.ndarray
    O_pos: np.ndarray
    O_neg: np.ndarray
    alpha_plus: float
    alpha_minus: float
    kappa: int
    lam: float


def sestm_screen(stats: screen.WordStats, alpha_plus: float, alpha_minus: float,
                 kappa: int) -> np.ndarray:
    """Word ids with f_j >= pi + alpha_plus or f_j <= pi - alpha_minus, and n_j >= kappa.

    Uses the training base rate pi (the paper's main text, eq. 6); the paper's Appendix writes 1/2.
    """
    pi = stats.base_rate
    keep = ((stats.f >= pi + alpha_plus) | (stats.f <= pi - alpha_minus)) & (stats.n >= kappa)
    return np.flatnonzero(keep & (stats.n > 0))


def alphas_for_top(stats: screen.WordStats, kappa: float, n_each: int) -> tuple[float, float]:
    """Thresholds (alpha+, alpha-) that keep the n_each most positive and n_each most negative
    words among those with n_j >= kappa (the paper sets alpha so each side has 25/50/100 words)."""
    cand = np.flatnonzero((stats.n >= kappa) & (stats.n > 0))
    f = stats.f[cand]
    pi = stats.base_rate
    up = np.sort(f[f > pi])[::-1]
    dn = np.sort(f[f < pi])
    a_plus = float(up[min(n_each, len(up)) - 1] - pi) if len(up) else np.inf
    a_minus = float(pi - dn[min(n_each, len(dn)) - 1]) if len(dn) else np.inf
    return a_plus, a_minus


def _select_columns(X: sp.spmatrix, words: np.ndarray) -> sp.csr_matrix:
    return sp.csr_matrix(X)[:, np.asarray(words)].tocsr()


def sestm_fit(X: sp.spmatrix, y: np.ndarray, ret: np.ndarray, words: np.ndarray,
              alpha_plus: float = float("nan"), alpha_minus: float = float("nan"),
              kappa: int = 0, lam: float = 1.0) -> SESTMModel:
    """Estimate O+ and O- on the screened words (paper eqs. 8-10).

    p_hat_i = rank(ret_i)/n over all n training docs; D~ = counts on S divided by the row sum
    (docs with no S-word dropped); O_hat = D~^T W^T (W W^T)^-1 with W = [p; 1-p] over the kept docs;
    negatives set to 0 and each column renormalised to sum 1. ``y`` is only length-checked (the
    paper uses ranks of returns, not signs). Columns of all zeros become uniform (with a warning).
    """
    words = np.asarray(words, dtype=np.int64)
    ret = np.asarray(ret, dtype=np.float64)
    if len(ret) != X.shape[0] or len(y) != X.shape[0]:
        raise ValueError("X, y and ret must have the same number of rows")
    if len(words) == 0:
        raise ValueError("no words selected")
    p_hat = rankdata(ret, method="average") / len(ret)
    XS = _select_columns(X, words).astype(np.float64)
    s = np.asarray(XS.sum(axis=1)).ravel()
    keep = s > 0
    if keep.sum() < 3:
        raise ValueError("fewer than 3 documents contain a selected word")
    D = sp.diags(1.0 / s[keep]) @ XS[keep]
    p = p_hat[keep]
    W = np.vstack([p, 1.0 - p])
    WWt = W @ W.T
    if abs(np.linalg.det(WWt)) < 1e-12:
        raise ValueError("W W^T is singular (return ranks are degenerate)")
    O = np.asarray(D.T @ W.T) @ np.linalg.inv(WWt)
    O = np.maximum(O, 0.0)
    sums = O.sum(axis=0)
    for c in range(2):
        if sums[c] <= 0:
            log.warning("topic column %d is all zero after truncation; using uniform", c)
            O[:, c] = 1.0 / len(words)
        else:
            O[:, c] /= sums[c]
    return SESTMModel(words=words, O_pos=O[:, 0], O_neg=O[:, 1], alpha_plus=float(alpha_plus),
                      alpha_minus=float(alpha_minus), kappa=int(kappa), lam=float(lam))


def sestm_score(X: sp.spmatrix, m: SESTMModel, n_iter: int = 45) -> np.ndarray:
    """Penalised-MLE sentiment p_hat - 0.5 for every document at once.

    Maximises sum_j h_j log(p O+_j + (1-p) O-_j) + lam log(p(1-p)) with h = d_S / s (paper eq. 11,
    which normalises the likelihood by s but not the penalty). The objective is strictly concave in
    p, so its derivative is strictly decreasing and vectorised bisection on (0,1) finds the unique
    maximiser for all documents together. Documents with no S-word score exactly 0.0.
    """
    XS = _select_columns(X, m.words)
    n = XS.shape[0]
    s = np.asarray(XS.sum(axis=1)).ravel()
    rows = np.flatnonzero(s > 0)
    out = np.zeros(n)
    if len(rows) == 0:
        return out
    Xr = XS[rows]
    cnt = np.diff(Xr.indptr)
    r_of = np.repeat(np.arange(len(rows)), cnt)
    h = Xr.data.astype(np.float64) / s[rows][r_of]
    op, om = m.O_pos[Xr.indices], m.O_neg[Xr.indices]
    delta = op - om
    lo, hi = np.full(len(rows), _EPS), np.full(len(rows), 1.0 - _EPS)
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        pm = mid[r_of]
        den = pm * op + (1.0 - pm) * om
        term = np.divide(h * delta, den, out=np.zeros_like(h), where=den > 0)
        g = np.bincount(r_of, weights=term, minlength=len(rows)) + m.lam * (1.0 / mid - 1.0 / (1.0 - mid))
        up = g > 0
        lo = np.where(up, mid, lo)
        hi = np.where(up, hi, mid)
    out[rows] = 0.5 * (lo + hi) - 0.5
    return out


_DEFAULT_GRID = {"n_each": (25, 50, 100, 250, 500), "kappa_q": (0.86, 0.90, 0.94), "lam": (1.0, 5.0, 10.0)}


def _kappa_from_quantile(stats: screen.WordStats, q: float) -> int:
    present = stats.n[stats.n > 0]
    return int(np.quantile(present, q)) if len(present) else 0


def _rank_loss(score: np.ndarray, ret_va: np.ndarray) -> float:
    return float(np.mean(np.abs(score + 0.5 - rankdata(ret_va) / len(ret_va))))


def within_day_auc_point(score: np.ndarray, y: np.ndarray, days: np.ndarray) -> float:
    """AUC over positive-negative pairs from the same day (ties average); no bootstrap."""
    df = pd.DataFrame({"s": score, "y": y, "d": days})
    df["r"] = df.groupby("d")["s"].rank(method="average")
    g = df.groupby("d")
    npos = g["y"].sum().to_numpy(float)
    ntot = g["y"].size().to_numpy(float)
    rpos = df[df["y"] == 1].groupby("d")["r"].sum().reindex(g.size().index, fill_value=0.0).to_numpy()
    P = npos * (ntot - npos)
    return float((rpos - npos * (npos + 1) / 2).sum() / P.sum()) if P.sum() > 0 else float("nan")


def sestm_tune(X_tr, y_tr, ret_tr, X_va, y_va, grid: dict | None = None,
               ret_va: np.ndarray | None = None, criterion: str = "l1",
               days_va: np.ndarray | None = None) -> tuple[SESTMModel, pd.DataFrame]:
    """Grid-search (n_each per side, kappa quantile, lam); refit the winner on train + validation.

    grid keys: ``n_each`` (words per side; |S| = 2*n_each, so 50..1000 by default), ``kappa_q``
    (quantiles of the document-frequency distribution, as in the paper), ``lam``. alpha+ / alpha-
    are implied (alphas_for_top). criterion "l1" (paper: mean |p_hat - standardised return rank| on
    the validation set; needs ``ret_va``) or "auc" (validation AUC for y_va). Falls back to AUC when
    ret_va is None. criterion "wd_auc" (DESIGN.md 3.4): validation within-day AUC; needs
    ``days_va``. Returns (refit model, table with n_words, l1, auc per cell, best first).
    """
    g = {**_DEFAULT_GRID, **(grid or {})}
    if criterion == "l1" and ret_va is None:
        criterion = "auc"
    stats = screen.word_stats(X_tr, y_tr)
    rows, models = [], {}
    for q, n_each in itertools.product(g["kappa_q"], g["n_each"]):
        kappa = _kappa_from_quantile(stats, q)
        ap, am = alphas_for_top(stats, kappa, n_each)
        words = sestm_screen(stats, ap, am, kappa)
        if len(words) == 0:
            continue
        try:
            base = sestm_fit(X_tr, y_tr, ret_tr, words, ap, am, kappa, 1.0)
        except ValueError as exc:
            log.warning("skipping cell q=%s n_each=%s: %s", q, n_each, exc)
            continue
        for lam in g["lam"]:
            m = replace(base, lam=float(lam))
            sc = sestm_score(X_va, m)
            auc = roc_auc_score(y_va, sc) if len(np.unique(y_va)) == 2 else np.nan
            l1 = _rank_loss(sc, ret_va) if ret_va is not None else np.nan
            wd = within_day_auc_point(sc, y_va, days_va) if days_va is not None else np.nan
            rows.append(dict(kappa_q=q, kappa=kappa, n_each=n_each, n_words=len(words), lam=lam,
                             alpha_plus=ap, alpha_minus=am, l1=l1, auc=auc, wd_auc=wd))
            models[len(rows) - 1] = m
    if not rows:
        raise ValueError("no grid cell produced a model")
    table = pd.DataFrame(rows)
    if criterion == "wd_auc" and days_va is None:
        raise ValueError("criterion wd_auc needs days_va")
    key = table["l1"] if criterion == "l1" else -table["wd_auc" if criterion == "wd_auc" else "auc"]
    best = int(key.idxmin())
    table = table.assign(best=(table.index == best))
    best_row = table.loc[best]
    y_all = np.concatenate([y_tr, y_va])
    ret_all = np.concatenate([ret_tr, ret_va if ret_va is not None else np.where(y_va == 1, 1.0, -1.0)])
    # Pool the statistics and stack only the selected columns (memory: the full matrices are large).
    st_all = screen.pool_stats(stats, screen.word_stats(X_va, y_va), X_tr.shape[0], X_va.shape[0])
    ap, am = alphas_for_top(st_all, best_row.kappa, int(best_row.n_each))
    words = sestm_screen(st_all, ap, am, int(best_row.kappa))
    Xs = sp.vstack([sp.csr_matrix(X_tr)[:, words], sp.csr_matrix(X_va)[:, words]], format="csr")
    final = sestm_fit(Xs, y_all, ret_all, np.arange(len(words)), ap, am, int(best_row.kappa), float(best_row.lam))
    final = replace(final, words=np.asarray(words, dtype=np.int64))
    sort_col = {"l1": "l1", "wd_auc": "wd_auc"}.get(criterion, "auc")
    return final, table.sort_values(sort_col, ascending=criterion == "l1").reset_index(drop=True)
