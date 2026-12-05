"""Prepare the inputs that the grid comparison's GPU job and run_grid.py read.

Run after run_window.py (both steps). Writes:
  PROCESSED/window/pb_splits.parquet   PhraseBank split for the human-label column (DESIGN.md 3.3)
  DATA_ROOT/pod/data/pb.parquet        the same split, indexed by sentence_id (for gpu/pod_job.py)
  DATA_ROOT/pod/data/windows.parquet   doc_id, window_text, ticker, is_test; price-event articles removed
  DATA_ROOT/pod/data/models/finbert/   FinBERT-pretrain re-saved as safetensors (--finbert)

Usage: python3 hc_sentiment/prepare_gpu_inputs.py [--finbert] [--out-root DIR]
--out-root writes everything under DIR instead (used to check a rebuild against the original files).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hc_sentiment import config  # noqa: E402
from hc_sentiment.data.pb_split import make_pb_splits  # noqa: E402
from hc_sentiment.evaluation.phrasebank import load_phrasebank  # noqa: E402

FINBERT = "yiyanghkust/finbert-pretrain"
FINBERT_REVISION = "88ab954a"  # revision used for the reported results


def write_pb(win_dir: Path, pod_dir: Path) -> pd.DataFrame:
    """>=50%-agreement PhraseBank, positive vs negative, stratified 70/10/20 split (seed 236)."""
    pb = make_pb_splits(load_phrasebank(config.PHRASEBANK_DIR, "50"), seed=config.SEED)
    pb.to_parquet(win_dir / "pb_splits.parquet", index=False)
    pb.set_index("sentence_id").to_parquet(pod_dir / "pb.parquet")
    return pb


def write_windows(win_dir: Path, pod_dir: Path) -> pd.DataFrame:
    """Every window outside price-event articles, flagged test (2022-23) or not."""
    w = pd.read_parquet(config.PROCESSED / "window" / "windows.parquet",
                        columns=["doc_id", "window_text", "ticker", "year", "price_event"])
    w = w[~w["price_event"]].copy()
    w["is_test"] = w["year"].isin(config.TEST_YEARS)
    out = w[["doc_id", "window_text", "ticker", "is_test"]].reset_index(drop=True)
    out.to_parquet(pod_dir / "windows.parquet", index=False)
    return out


def write_finbert(pod_dir: Path) -> None:
    """FinBERT-pretrain with its pretraining heads, saved as safetensors with a lower-casing tokenizer."""
    from transformers import BertForPreTraining, BertTokenizerFast

    dest = pod_dir / "models" / "finbert"
    model = BertForPreTraining.from_pretrained(FINBERT, revision=FINBERT_REVISION)
    tok = BertTokenizerFast.from_pretrained(FINBERT, revision=FINBERT_REVISION, do_lower_case=True)
    model.save_pretrained(dest, safe_serialization=True)
    tok.save_pretrained(dest)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--finbert", action="store_true", help="also download and re-save FinBERT (~440 MB)")
    ap.add_argument("--out-root", type=Path, default=None)
    a = ap.parse_args()
    win_dir = (a.out_root / "window") if a.out_root else config.PROCESSED / "window"
    pod_dir = (a.out_root / "pod_data") if a.out_root else config.DATA_ROOT / "pod" / "data"
    win_dir.mkdir(parents=True, exist_ok=True)
    pod_dir.mkdir(parents=True, exist_ok=True)
    pb = write_pb(win_dir, pod_dir)
    print(f"phrasebank: {pb['split'].value_counts().to_dict()}")
    w = write_windows(win_dir, pod_dir)
    print(f"windows: {len(w)} ({int(w['is_test'].sum())} test)")
    if a.finbert:
        write_finbert(pod_dir)
        print("finbert saved")


if __name__ == "__main__":
    main()
