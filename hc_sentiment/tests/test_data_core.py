"""Stage A tests: tokenizer, ingest, price parsing, trading days, labels, trade returns."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hc_sentiment.data.ingest import ingest_csv, truncate_partial_record
from hc_sentiment.data.labels import compute_labels
from hc_sentiment.data.prices import PriceIndex, build_prices, calendar_index, read_price_csv, trading_calendar
from hc_sentiment.data.text import STOPWORDS, count_matrix, tokenize
from hc_sentiment.data.trade_returns import compute_trade_returns

CAL = pd.bdate_range("2020-01-06", periods=30)  # Mon 6 Jan 2020 onwards


def make_prices(closes: dict[str, np.ndarray], opens: dict[str, np.ndarray] | None = None) -> pd.DataFrame:
    frames = []
    for tk, c in closes.items():
        o = opens[tk] if opens else c
        frames.append(pd.DataFrame({"ticker": tk, "date": CAL[: len(c)], "open_adj": o, "close_adj": c}))
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------- tokenizer
def test_data_tokenize_rules():
    toks = tokenize("The Company's profit ROSE 5% -- a big win; x, up2date!")
    assert toks == ["company", "profit", "rose", "big", "win", "date"]
    assert "the" in STOPWORDS and tokenize(None) == []  # type: ignore[arg-type]


def test_data_count_matrix_counts_and_doc_len():
    vocab = {"profit": 0, "loss": 1, "zzz": 2}
    X, dl = count_matrix(["Profit profit and LOSS, other words", "", "nothing here"], vocab)
    assert X.dtype == np.int32 and dl.dtype == np.int32 and X.shape == (3, 3)
    assert X.toarray().tolist() == [[2, 1, 0], [0, 0, 0], [0, 0, 0]]
    assert dl.tolist() == [4, 0, 0]  # OOV tokens count in doc_len; stopwords (and, other, here) do not


# ------------------------------------------------------------------- ingest
BODY = "word " * 60  # 300 chars


def csv_text(extra_tail: str = "") -> str:
    hdr = "Unnamed: 0,Date,Article_title,Stock_symbol,Url,Publisher,Author,Article,Lsa_summary,Luhn_summary,Textrank_summary,Lexrank_summary\n"
    rows = [
        f'0.0,2018-03-03 00:00:00 UTC,Title one,aapl,http://u/1,P,,"Line one\nline two with ""quote"", comma {BODY}",s,s,s,s\n',
        f"1.0,2010-01-01 00:00:00 UTC,Too old,AAPL,http://u/2,P,,{BODY},s,s,s,s\n",
        f"2.0,2018-03-04 00:00:00 UTC,No ticker,,http://u/3,P,,{BODY},s,s,s,s\n",
        "3.0,2018-03-05 00:00:00 UTC,Short body,MSFT,http://u/4,P,,tiny,s,s,s,s\n",
        f"4.0,garbage,Bad date,MSFT,http://u/5,P,,{BODY},s,s,s,s\n",
        f"5.0,2023-12-16 23:00:00 UTC,Late,MSFT,http://u/6,P,,{BODY},s,s,s,s\n",
        f"6.0,2024-02-01 00:00:00 UTC,Too new,MSFT,http://u/7,P,,{BODY},s,s,s,s\n",
    ]
    return hdr + "".join(rows) + extra_tail


def test_data_ingest_parsing_and_date_filter(tmp_path):
    src = tmp_path / "news.csv"
    src.write_text(csv_text())
    rep = ingest_csv(src, tmp_path / "raw.parquet", "2016-12-01", "2023-12-31", chunksize=3)
    df = pd.read_parquet(tmp_path / "raw.parquet")
    assert df["ticker"].tolist() == ["AAPL", "MSFT"]
    assert df["date"].dt.strftime("%Y-%m-%d").tolist() == ["2018-03-03", "2023-12-16"]
    assert "line two" in df["text"].iloc[0] and '"quote"' in df["text"].iloc[0]
    assert df["row_id"].tolist() == [0, 5]
    assert (rep["rows_read"], rep["rows_kept"], rep["bad_date"], rep["out_of_date_range"],
            rep["empty_ticker"], rep["short_text"]) == (7, 2, 1, 2, 1, 1)


def test_data_truncate_partial_record(tmp_path):
    src, dst = tmp_path / "s.csv", tmp_path / "d.csv"
    src.write_text(csv_text(f'7.0,2018-05-05 00:00:00 UTC,Cut off,MSFT,http://u/8,P,,"half an article\nwith newline'))
    truncate_partial_record(src, dst)
    rep = ingest_csv(dst, tmp_path / "raw.parquet", "2016-12-01", "2023-12-31")
    assert rep["rows_read"] == 7 and rep["rows_kept"] == 2


# ------------------------------------------------------------------- prices
def test_data_price_parsing_adjustment_and_column_order(tmp_path):
    (tmp_path / "aaa.csv").write_text(
        "date,open,high,low,close,adj close,volume\n"
        "2020-01-08,12,13,11,10,5,100\n2020-01-07,8,9,7,10,5,100\n2020-01-06,0,9,7,10,5,100\n")
    (tmp_path / "BBB.csv").write_text(
        "date,volume,open,high,low,close,adj close\n"
        "2020-01-08,100,12,13,11,10,5\n2020-01-07,100,8,9,7,10,5\n")
    (tmp_path / "BAD.csv").write_text("date,close\n2020-01-08,1\n")
    a, b = read_price_csv(tmp_path / "aaa.csv"), read_price_csv(tmp_path / "BBB.csv")
    assert a["ticker"].iloc[0] == "AAA"
    assert a["date"].is_monotonic_increasing
    assert a["close_adj"].tolist() == [5, 5, 5]
    assert a["open_adj"].tolist()[1:] == [4.0, 6.0]  # open * adj / close
    assert np.isnan(a["open_adj"].iloc[0])           # non-positive open -> NaN
    assert b[["date", "open_adj", "close_adj"]].equals(a.iloc[1:][["date", "open_adj", "close_adj"]].reset_index(drop=True))
    assert read_price_csv(tmp_path / "BAD.csv").empty
    rep = build_prices(tmp_path, tmp_path / "out" / "p.parquet", "2020-01-07", "2020-12-31")
    assert rep["n_files"] == 3 and rep["n_files_unusable"] == 1 and rep["n_rows"] == 4


def test_data_weekend_article_maps_to_next_trading_day():
    idx = calendar_index(pd.to_datetime(["2020-01-10", "2020-01-11", "2020-01-12", "2020-01-13", "2030-01-01"]), CAL)
    days = [CAL[i] if i >= 0 else None for i in idx]
    assert days[0] == pd.Timestamp("2020-01-10")          # Friday: itself
    assert days[1] == days[2] == days[3] == pd.Timestamp("2020-01-13")  # Sat, Sun -> Monday
    assert idx[4] == -1                                    # beyond the calendar


def test_data_trading_calendar_needs_market():
    p = make_prices({"SPY": np.arange(1, 6, dtype=float)})
    assert len(trading_calendar(p, "SPY")) == 5
    with pytest.raises(ValueError):
        trading_calendar(p, "IVV")


# ------------------------------------------------------- labels, trade returns
def build_index():
    n = 30
    spy = 100 + np.arange(n, dtype=float)
    stk = 50 * 1.01 ** np.arange(n)
    stk_open = stk * 0.99
    prices = make_prices({"SPY": spy, "STK": stk}, {"SPY": spy, "STK": stk_open})
    return spy, stk, stk_open, PriceIndex(prices, CAL)


def test_data_label_window_is_t_minus_2_close_to_t_plus_1_close_minus_market():
    spy, stk, _, index = build_index()
    t = 10
    clean = pd.DataFrame({"doc_id": [0], "ticker": ["STK"], "date": [CAL[t]], "tdate": [CAL[t]]})
    lab = compute_labels(clean, index, CAL, "SPY")
    expected = (stk[t + 1] / stk[t - 2] - 1) - (spy[t + 1] / spy[t - 2] - 1)
    assert lab["ret_lbl"].iloc[0] == pytest.approx(expected)
    assert lab["y"].iloc[0] == 1 and lab["y"].dtype == np.int8
    assert lab["year"].iloc[0] == 2020 and clean.shape == (1, 4)  # input untouched


def test_data_label_nonpositive_excess_return_is_zero():
    n = 30
    prices = make_prices({"SPY": 100 * 1.02 ** np.arange(n), "FLAT": np.full(n, 10.0)})
    index = PriceIndex(prices, CAL)
    clean = pd.DataFrame({"doc_id": [0], "ticker": ["FLAT"], "date": [CAL[5]], "tdate": [CAL[5]]})
    lab = compute_labels(clean, index, CAL, "SPY")
    assert lab["ret_lbl"].iloc[0] < 0 and lab["y"].iloc[0] == 0


def test_data_trade_returns_entry_at_tdate_plus_2_open_and_nan_at_end():
    _, _, stk_open, index = build_index()
    t = 10
    clean = pd.DataFrame({"ticker": ["STK", "STK", "STK"],
                          "tdate": [CAL[t], CAL[t], CAL[28]]})  # duplicate key collapses
    tr = compute_trade_returns(clean, index, CAL, entry_lag=2)
    assert len(tr) == 2 * 3 and set(tr["hold"]) == {1, 3, 5}
    for h in (1, 3, 5):
        got = tr[(tr["tdate"] == CAL[t]) & (tr["hold"] == h)]["ret_trade"].iloc[0]
        assert got == pytest.approx(stk_open[t + 2 + h] / stk_open[t + 2] - 1)
    late = tr[tr["tdate"] == CAL[28]]
    assert late["ret_trade"].isna().all()  # entry at index 30 is past the data: NaN, row kept
