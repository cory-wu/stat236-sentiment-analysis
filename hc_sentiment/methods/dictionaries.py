"""Fixed word lists and the shared word-list scorer for the grid (DESIGN.md 3.5, 4.1).

Every signed word list (Harvard GI, LM, both HC dictionaries) is scored with
    s_i = (n_pos - n_neg) / (n_pos + n_neg),   0 where no listed word occurs,
so that comparisons between lists are not comparisons between scoring rules.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from hc_sentiment.methods.lm import lm_wordlists  # noqa: F401  (re-exported for run_grid)

_SENSE = re.compile(r"#\d+$")


def gi_wordlists(gi_csv: Path) -> tuple[frozenset[str], frozenset[str], int]:
    """Harvard IV-4 Positiv / Negativ, sense markers stripped, lowercased.

    A word is positive (negative) if any of its senses is tagged Positiv (Negativ); words on
    both lists after stripping are dropped. Returns (positive, negative, n_dropped_both).
    """
    d = pd.read_csv(gi_csv, usecols=["Entry", "Positiv", "Negativ"], dtype=str)
    word = d["Entry"].str.strip().str.replace(_SENSE, "", regex=True).str.lower()
    pos = set(word[d["Positiv"].notna()])
    neg = set(word[d["Negativ"].notna()])
    both = pos & neg
    return frozenset(pos - both), frozenset(neg - both), len(both)


def signed_weights(vocab: dict[str, int], pos: frozenset[str], neg: frozenset[str]) -> np.ndarray:
    """+1 / -1 / 0 weight per vocabulary column."""
    w = np.zeros(len(vocab), np.float64)
    for word, j in vocab.items():
        if word in pos:
            w[j] = 1.0
        elif word in neg:
            w[j] = -1.0
    return w


def list_score(X: sp.csr_matrix, weights: np.ndarray) -> np.ndarray:
    """(n_pos - n_neg) / (n_pos + n_neg) per row for sign weights in {-1, 0, +1}; 0 if no listed word."""
    w = np.sign(np.asarray(weights, dtype=np.float64))
    num = np.asarray(X @ w).ravel()
    den = np.asarray(X @ np.abs(w)).ravel()
    return np.divide(num, den, out=np.zeros_like(num), where=den > 0)
