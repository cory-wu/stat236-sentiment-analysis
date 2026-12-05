"""Build the common text windows for the grid comparison (DESIGN.md 3.2).

Writes PROCESSED/window/windows.parquet: doc_id, window_text, n_tokens, cap_hit, plus
ticker, title, tdate, year, y, ret_lbl, price_event. Usage: python3 hc_sentiment/run_window.py
"""
from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hc_sentiment import config  # noqa: E402
from hc_sentiment.data import window  # noqa: E402
from hc_sentiment.data.price_events import is_price_event  # noqa: E402

WINDOW_DIR = config.PROCESSED / "window"
WINDOWS = WINDOW_DIR / "windows.parquet"


def raw_batches(path: Path):
    """Yield (row_id, text) frames, one parquet row group at a time."""
    f = pq.ParquetFile(path)
    for g in range(f.num_row_groups):
        yield f.read_row_group(g, columns=["row_id", "text"]).to_pandas()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    from transformers import AutoTokenizer

    t0 = time.time()
    arts = pd.read_parquet(config.ARTICLES_CLEAN)
    lab = pd.read_parquet(config.LABELS)
    tok = AutoTokenizer.from_pretrained(window.TOKENIZER_NAME)
    w = window.build_windows(arts[["doc_id", "row_id", "title"]], raw_batches(config.ARTICLES_RAW), tok)
    meta = arts[["doc_id", "ticker", "title", "tdate"]].merge(lab[["doc_id", "year", "y", "ret_lbl"]], on="doc_id")
    meta["price_event"] = is_price_event(meta["title"])
    out = w.merge(meta, on="doc_id", how="left").sort_values("doc_id")
    WINDOW_DIR.mkdir(parents=True, exist_ok=True)
    out.to_parquet(WINDOWS, index=False)
    print(f"windows: {len(out)} docs, mean tokens {out['n_tokens'].mean():.0f}, "
          f"at limit {(out['n_tokens'] >= window.BODY_TOKENS).mean():.1%}, cap hits {int(out['cap_hit'].sum())}, "
          f"price events {int(out['price_event'].sum())}, {time.time() - t0:.0f}s")


def build_window_dtm() -> None:
    """Spec 3.2: vocabulary (df >= MIN_DF among 2017-21 windows outside price events, plus every
    LM and GI word) and counts for every window; rows indexed by doc_id."""
    import json

    import numpy as np
    import scipy.sparse as sp

    from hc_sentiment.data import dtm
    from hc_sentiment.methods.dictionaries import gi_wordlists

    t0 = time.time()
    w = pd.read_parquet(WINDOWS, columns=["doc_id", "window_text", "year", "price_event"])
    if not np.array_equal(w["doc_id"].to_numpy(), np.arange(len(w))):
        raise ValueError("windows are not doc_id 0..n-1")
    is_train = (w["year"].isin(config.TRAIN_YEARS) & ~w["price_event"]).to_numpy()
    gp, gn, _ = gi_wordlists(config.RAW / "gi" / "HIV-4.csv")
    extra = dtm.read_lm_words(config.LM_CSV) | set(gp) | set(gn)

    def batches(size: int = 20000):
        for s in range(0, len(w), size):
            yield w["doc_id"].to_numpy()[s:s + size], w["window_text"].tolist()[s:s + size]

    vocab = dtm.build_vocab(batches, is_train, config.MIN_DF, extra)
    X, doc_len = dtm.build_dtm(batches, vocab, len(w))
    sp.save_npz(WINDOW_DIR / "dtm.npz", X)
    (WINDOW_DIR / "vocab.json").write_text(json.dumps(vocab))
    pd.DataFrame({"doc_id": w["doc_id"], "doc_len": doc_len, "year": w["year"]}).to_parquet(WINDOW_DIR / "doc_meta.parquet")
    print(f"window dtm: {X.shape}, nnz {X.nnz}, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    build_window_dtm() if "--dtm" in sys.argv else main()
