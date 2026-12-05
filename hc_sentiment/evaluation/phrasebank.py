"""Financial PhraseBank (Malo et al. 2014) loading and dictionary evaluation."""
from __future__ import annotations

import itertools
import logging
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.stats import spearmanr

from hc_sentiment.evaluation.metrics import auc, coverage

log = logging.getLogger(__name__)
LABELS = ("negative", "neutral", "positive")
ORDINAL = {"negative": -1, "neutral": 0, "positive": 1}
AGREEMENTS = ("50", "66", "75", "All")
CountFn = Callable[[list[str], dict[str, int]], tuple[csr_matrix, np.ndarray]]


def _find(directory: Path, agreement: str) -> Path:
    name = f"Sentences_{'All' if str(agreement).lower() in ('all', '100') else agreement}Agree.txt"
    hits = sorted(Path(directory).rglob(name))
    if not hits:
        raise FileNotFoundError(f"{name} not found under {directory}")
    return hits[0]


def load_phrasebank(dir: Path, agreement: str = "50") -> pd.DataFrame:  # noqa: A002
    """Read Sentences_<agreement>Agree.txt (latin-1, `sentence@label`) into [sentence, label].

    Splits on the last '@' (sentences may contain '@'); skips malformed lines with a warning.
    """
    rows, bad = [], 0
    with open(_find(dir, agreement), encoding="latin-1") as fh:
        for ln in fh:
            ln = ln.rstrip("\r\n")
            sent, _, lab = ln.rpartition("@")
            if lab in LABELS and sent:
                rows.append((sent, lab))
            elif ln.strip():
                bad += 1
    if bad:
        log.warning("phrasebank: skipped %d malformed lines", bad)
    return pd.DataFrame(rows, columns=["sentence", "label"])


def load_phrasebank_levels(dir: Path) -> pd.DataFrame:  # noqa: A002
    """All agreement levels stacked, with an `agreement` column (levels are nested subsets)."""
    parts = []
    for a in AGREEMENTS:
        df = load_phrasebank(dir, a)
        parts.append(df.assign(agreement=a))
    return pd.concat(parts, ignore_index=True)


def _default_count_fn() -> CountFn:
    from hc_sentiment.data.text import count_matrix
    return count_matrix


def evaluate_on_phrasebank(score_fns: dict[str, Callable[[csr_matrix, np.ndarray], np.ndarray]],
                           vocab: dict[str, int], df: pd.DataFrame,
                           count_fn: CountFn | None = None) -> pd.DataFrame:
    """Score sentences with each fn(X, doc_len) and compare to human labels.

    Per method and agreement level (column `agreement` of df if present, else "all"):
    AUC positive vs negative (neutral dropped), Spearman with the ordinal label (all
    sentences), coverage (share non-zero), and class counts.
    """
    count_fn = count_fn or _default_count_fn()
    X, dl = count_fn(df["sentence"].tolist(), vocab)
    scores = {k: np.asarray(f(X, dl), dtype=float) for k, f in score_fns.items()}
    lev = df["agreement"].to_numpy() if "agreement" in df else np.array(["all"] * len(df))
    lab = df["label"].to_numpy()
    rows = []
    for a in pd.unique(lev):
        m = lev == a
        pn = m & (lab != "neutral")
        for name, s in scores.items():
            ordinal = np.array([ORDINAL[v] for v in lab[m]])
            rho = spearmanr(s[m], ordinal).statistic if np.ptp(s[m]) > 0 else np.nan
            rows.append({"method": name, "agreement": a, "n": int(m.sum()), "n_pos": int((lab[m] == "positive").sum()),
                         "n_neg": int((lab[m] == "negative").sum()),
                         "auc_pos_vs_neg": auc(s[pn], (lab[pn] == "positive").astype(int)),
                         "spearman": float(rho), "coverage": coverage(s[m])})
    return pd.DataFrame(rows)


def fit_hc_on_phrasebank(df: pd.DataFrame, vocab: dict[str, int], count_fn: CountFn | None = None,
                         min_count: int = 5, seed: int = 0, weight: str = "sign"):
    """HC dictionary trained on human labels (positive=1 vs negative=0; neutral dropped).

    Sentences are independent, so no day clustering (calibrate=False). min_count defaults
    to 5 because the corpus is small (~1,800 non-neutral sentences).
    """
    from hc_sentiment.methods.hc import fit_hc

    count_fn = count_fn or _default_count_fn()
    d = df[df["label"] != "neutral"].drop_duplicates("sentence")
    X, _ = count_fn(d["sentence"].tolist(), vocab)
    y = (d["label"] == "positive").to_numpy().astype(np.int8)
    return fit_hc(X, y, days=None, min_count=min_count, weight=weight, calibrate=False, seed=seed)


def wordlist_overlap(lists: dict[str, set[str]]) -> pd.DataFrame:
    """Pairwise overlap: columns a, b, size_a, size_b, intersection, jaccard (a before b)."""
    rows = []
    for (a, sa), (b, sb) in itertools.combinations(lists.items(), 2):
        inter = len(sa & sb)
        union = len(sa | sb)
        rows.append({"a": a, "b": b, "size_a": len(sa), "size_b": len(sb), "intersection": inter,
                     "jaccard": inter / union if union else float("nan")})
    return pd.DataFrame(rows, columns=["a", "b", "size_a", "size_b", "intersection", "jaccard"])
