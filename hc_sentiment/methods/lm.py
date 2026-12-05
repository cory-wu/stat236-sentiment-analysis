"""Loughran-McDonald dictionary scoring (fixed word lists, no training)."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse as sp

log = logging.getLogger(__name__)


def lm_wordlists(lm_csv: Path) -> tuple[frozenset[str], frozenset[str]]:
    """Read the LM master dictionary CSV; return lowercased (positive, negative) word sets.

    Assumes columns ``Word``, ``Positive`` and ``Negative`` where a non-zero entry
    (the year the word was added) marks list membership.
    """
    df = pd.read_csv(lm_csv, usecols=["Word", "Positive", "Negative"])
    words = df["Word"].astype(str).str.lower()
    pos = frozenset(words[pd.to_numeric(df["Positive"], errors="coerce").fillna(0) > 0])
    neg = frozenset(words[pd.to_numeric(df["Negative"], errors="coerce").fillna(0) > 0])
    return pos, neg


def lm_score(X: sp.csr_matrix, vocab: dict[str, int], pos: frozenset[str],
             neg: frozenset[str], doc_len: np.ndarray) -> np.ndarray:
    """(n_pos - n_neg) / max(doc_len, 1) per document.

    Assumes X columns follow ``vocab``; list words missing from the vocabulary are ignored.
    A word in both lists (should not happen) counts as zero.
    """
    w = np.zeros(X.shape[1], dtype=np.float64)
    for word in pos:
        j = vocab.get(word)
        if j is not None:
            w[j] += 1.0
    for word in neg:
        j = vocab.get(word)
        if j is not None:
            w[j] -= 1.0
    num = np.asarray(sp.csr_matrix(X) @ w).ravel()
    return num / np.maximum(np.asarray(doc_len, dtype=np.float64), 1.0)
