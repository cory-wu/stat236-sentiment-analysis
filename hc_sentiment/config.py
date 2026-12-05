"""Shared paths and constants for the HC sentiment experiment (STAT 236).

Data live outside the repo, under DATA_ROOT (default ~/data/stat236, override with
the STAT236_DATA environment variable). Code never writes data into the repo.
Design: DESIGN.md at the repository root.
"""
from __future__ import annotations

import os
from pathlib import Path

DATA_ROOT = Path(os.environ.get("STAT236_DATA", Path.home() / "data" / "stat236"))

RAW = DATA_ROOT / "raw"
INTERIM = DATA_ROOT / "interim"
PROCESSED = DATA_ROOT / "processed"
RESULTS = DATA_ROOT / "results"
SAMPLE = DATA_ROOT / "sample"

# Raw inputs (written by the download step, see raw/MANIFEST.md)
FNSPID_CSV = RAW / "fnspid" / "nasdaq_exteral_data.csv"
PRICES_DIR = RAW / "prices" / "full_history"
FF_DIR = RAW / "ff"
LM_CSV = RAW / "lm" / "LM_MasterDictionary_1993-2025.csv"
PHRASEBANK_DIR = RAW / "phrasebank"

# Interim / processed artefacts
ARTICLES_RAW = INTERIM / "articles.parquet"
PRICES = INTERIM / "prices.parquet"
ARTICLES_CLEAN = PROCESSED / "articles_clean.parquet"
FILTER_REPORT = PROCESSED / "filter_report.json"
LABELS = PROCESSED / "labels.parquet"
DTM = PROCESSED / "dtm.npz"
VOCAB = PROCESSED / "vocab.json"
DOC_META = PROCESSED / "doc_meta.parquet"
TRADE_RETURNS = PROCESSED / "trade_returns.parquet"

# Sample period and split
FIRST_DATE = "2017-01-01"
LAST_DATE = "2023-12-31"
TRAIN_YEARS = (2017, 2018, 2019, 2020, 2021)
VALID_YEAR = 2021          # used only to tune SESTM (fit on 2017-2020, validate on 2021)
TEST_YEARS = (2022, 2023)

# Market proxy for market-adjusted returns
MARKET_TICKER = "SPY"

# Vocabulary: words kept if they appear in at least MIN_DF training-period articles,
# plus every Loughran-McDonald word (so LM scores are computed on the same matrix).
MIN_DF = 50

# Portfolio settings (used only to build trade returns in the data stage; not part of the grid comparison)
N_MAIN = 50
N_ROBUST = (25, 100)
ENTRY_LAG = 2              # enter at the open two trading days after the article's trading day
HOLD_MAIN = 1              # hold one day, open to open
HOLD_ROBUST = (3, 5)

SEED = 236
