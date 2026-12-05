"""Run Stage A: ingest -> prices -> clean (filters 1-4) -> labels -> trade returns -> DTM.

Each stage is skipped when its output exists (`--force` redoes all). `--sample` runs on the
range-downloaded head of the CSV in config.SAMPLE (outputs under config.SAMPLE too).
Usage: python3 hc_sentiment/run_data.py [--sample] [--force]
"""
from __future__ import annotations

import argparse
import json
import logging
import resource
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hc_sentiment import config as C  # noqa: E402
from hc_sentiment.data import clean as clean_mod  # noqa: E402
from hc_sentiment.data.ingest import ingest_csv, truncate_partial_record  # noqa: E402
from hc_sentiment.data.prices import build_prices  # noqa: E402
from hc_sentiment.data.report import update_report  # noqa: E402

log = logging.getLogger("run_data")


@dataclass(frozen=True)
class Paths:
    """Input and output locations for one run."""
    csv: Path
    prices_dir: Path
    raw: Path
    prices: Path
    clean: Path
    report: Path
    labels: Path
    dtm: Path
    vocab: Path
    doc_meta: Path
    trade: Path


def make_paths(sample: bool) -> Paths:
    """Full-run paths from config, or sample paths (inputs and outputs under config.SAMPLE)."""
    if not sample:
        return Paths(C.FNSPID_CSV, C.PRICES_DIR, C.ARTICLES_RAW, C.PRICES, C.ARTICLES_CLEAN, C.FILTER_REPORT,
                     C.LABELS, C.DTM, C.VOCAB, C.DOC_META, C.TRADE_RETURNS)
    s = C.SAMPLE
    return Paths(s / "nasdaq_sample_complete.csv", s / "prices", s / "interim" / "articles.parquet",
                 s / "interim" / "prices.parquet", s / "processed" / "articles_clean.parquet",
                 s / "processed" / "filter_report.json", s / "processed" / "labels.parquet",
                 s / "processed" / "dtm.npz", s / "processed" / "vocab.json",
                 s / "processed" / "doc_meta.parquet", s / "processed" / "trade_returns.parquet")


def _run(name: str, out: Path, force: bool, fn: Callable[[], dict[str, Any]], p: Paths, timings: dict) -> None:
    """Run one stage unless `out` exists; log counts and seconds."""
    if out.exists() and not force:
        print(f"[{name}] skipped (output exists)", flush=True)
        return
    t0 = time.time()
    result = fn()
    timings[name] = round(time.time() - t0, 2)
    update_report(p.report, name, result)
    mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
    print(f"[{name}] {timings[name]}s, peak RSS {mem:.2f} GB", flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = make_paths(args.sample)
    timings: dict[str, float] = {}
    if args.sample:
        src = C.SAMPLE / "nasdaq_sample.csv"
        if not p.csv.exists() or args.force:
            truncate_partial_record(src, p.csv)
    start = "2016-12-01"
    _run("ingest", p.raw, args.force, lambda: ingest_csv(p.csv, p.raw, start, C.LAST_DATE), p, timings)
    _run("prices", p.prices, args.force,
         lambda: build_prices(p.prices_dir, p.prices, "2016-06-01", "2024-03-31"), p, timings)
    _run("clean", p.clean, args.force,
         lambda: clean_mod.build_clean(p.raw, p.prices, p.clean, C.MARKET_TICKER, C.FIRST_DATE, C.LAST_DATE),
         p, timings)
    _run("labels", p.labels, args.force,
         lambda: clean_mod.build_labels(p.clean, p.prices, p.labels, C.MARKET_TICKER), p, timings)
    _run("trade_returns", p.trade, args.force,
         lambda: clean_mod.build_trade_returns(p.clean, p.prices, p.trade, C.MARKET_TICKER, C.ENTRY_LAG), p, timings)
    _run("dtm", p.dtm, args.force,
         lambda: clean_mod.build_dtm_stage(p.raw, p.clean, p.dtm, p.vocab, p.doc_meta, C.LM_CSV,
                                           C.TRAIN_YEARS, C.MIN_DF), p, timings)
    if timings:
        update_report(p.report, "timings_seconds", timings)
    print(json.dumps(json.loads(p.report.read_text()), indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
