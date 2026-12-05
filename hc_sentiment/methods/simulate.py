"""Synthetic corpora from the SESTM generative model, with optional day shocks that move both
the labels and the word distribution (so naive per-word tests are anti-conservative)."""
from __future__ import annotations

import numpy as np
from scipy import sparse as sp


def _sample_from_cdf(cdf_rows: np.ndarray, row: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Draw one category per token from row-specific cdfs, vectorised via a flattened cdf."""
    n_rows, v = cdf_rows.shape
    flat = (cdf_rows + np.arange(n_rows)[:, None]).ravel()
    q = rng.random(len(row)) + row
    idx = np.searchsorted(flat, q, side="right") - row * v
    return np.minimum(idx, v - 1)


def simulate_corpus(n_docs: int, vocab_size: int, n_pos_words: int, n_neg_words: int,
                    signal: float, doc_len: int, n_days: int, day_effect: float, seed: int,
                    sentiment_frac: float = 0.15, day_word_tilt: float | None = None,
                    noise: float = 1.0, n_day_words: int | None = None
                    ) -> tuple[sp.csr_matrix, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Simulate (X, y, ret, days, truth).

    Model: p_i ~ U(0,1). A fraction ``sentiment_frac`` of each doc's ~doc_len tokens are
    sentiment-charged and drawn from p_i O+ + (1-p_i) O- on the planted set S; positive word j has
    O+_j proportional to (1+signal), O-_j to (1-signal) (reversed for negative words), 0<=signal<1.
    The rest are neutral tokens from a Zipf(1) base distribution. Each day d has a shock u_d ~ N(0,1);
    ret_i = (p_i - 1/2) + day_effect*u_d + noise*eps_i, y_i = 1{ret_i > 0}. Neutral "day-topic"
    words (a random ``n_day_words`` of them, default 10% of the vocabulary) are up-weighted by
    exp(day_word_tilt*u_d) (default day_word_tilt = day_effect), so which neutral words appear on
    a day is correlated with that day's label shock: naive tests then see spurious word-label
    association. day_effect=0 gives an exactly null day structure. Docs are assigned to days uniformly.

    truth: pos_words, neg_words, S (sorted ids), O_pos, O_neg (full-vocab vectors, zero off S),
    p (true sentiment), u (day shocks), day_words, null_words (neutral ids).
    """
    rng = np.random.default_rng(seed)
    V = vocab_size
    tilt = day_effect if day_word_tilt is None else day_word_tilt
    perm = rng.permutation(V)
    pos, neg = np.sort(perm[:n_pos_words]), np.sort(perm[n_pos_words:n_pos_words + n_neg_words])
    S = np.sort(np.concatenate([pos, neg]))
    nd = max(1, V // 10) if n_day_words is None else n_day_words
    day_words = perm[n_pos_words + n_neg_words:n_pos_words + n_neg_words + nd]
    base = 1.0 / (rng.permutation(V) + 1.0)
    # planted words get a mid-frequency base mass so they are testable
    base_S = np.full(len(S), np.median(base) * 4.0)
    Op, Om = np.zeros(V), np.zeros(V)
    Op[pos], Om[pos] = base_S[0] * (1 + signal), base_S[0] * (1 - signal)
    Op[neg], Om[neg] = base_S[0] * (1 - signal), base_S[0] * (1 + signal)
    Op, Om = Op / Op.sum(), Om / Om.sum()
    neutral = base.copy()
    neutral[S] = 0.0
    p = rng.random(n_docs)
    days = rng.integers(0, n_days, size=n_docs)
    u = rng.standard_normal(n_days)
    ret = (p - 0.5) + day_effect * u[days] + noise * rng.standard_normal(n_docs)
    y = (ret > 0).astype(np.int8)
    s_i = rng.binomial(doc_len, sentiment_frac, size=n_docs)
    n_i = doc_len - s_i
    X = _tokens_to_counts(rng, p, days, u, s_i, n_i, Op, Om, neutral, day_words, tilt, n_days, V)
    truth = dict(pos_words=pos, neg_words=neg, S=S, O_pos=Op, O_neg=Om, p=p, u=u,
                 day_words=np.sort(day_words), null_words=np.setdiff1d(np.arange(V), S))
    return X, y, ret, days, truth


def _tokens_to_counts(rng, p, days, u, s_i, n_i, Op, Om, neutral, day_words, tilt, n_days, V):
    n = len(p)
    # sentiment tokens: topic chosen by Bernoulli(p_i), then word from O+ or O-
    doc_s = np.repeat(np.arange(n), s_i)
    topic = (rng.random(len(doc_s)) >= p[doc_s]).astype(np.int64)  # 0 -> O+, 1 -> O-
    cdf_t = np.vstack([np.cumsum(Op), np.cumsum(Om)])
    w_s = _sample_from_cdf(cdf_t, topic, rng)
    # neutral tokens: day-specific distribution
    q = np.tile(neutral, (n_days, 1))
    q[:, day_words] *= np.exp(tilt * u)[:, None]
    q /= q.sum(axis=1, keepdims=True)
    cdf_d = np.cumsum(q, axis=1)
    doc_n = np.repeat(np.arange(n), n_i)
    w_n = _sample_from_cdf(cdf_d, days[doc_n], rng)
    rows = np.concatenate([doc_s, doc_n])
    cols = np.concatenate([w_s, w_n])
    X = sp.coo_matrix((np.ones(len(rows), dtype=np.int32), (rows, cols)), shape=(n, V)).tocsr()
    X.sum_duplicates()
    return X
