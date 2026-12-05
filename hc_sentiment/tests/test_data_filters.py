"""Stage A tests: URL/ETF/price filters, dedup, vocabulary and DTM."""
from __future__ import annotations

import numpy as np
import pandas as pd

from hc_sentiment.data.dedup import jaccard, merge_near_duplicates, shingle_hashes
from hc_sentiment.data.dtm import build_dtm, build_vocab, doc_batches_from_raw, read_lm_words
from hc_sentiment.data.filters import (drop_etfs, drop_missing_prices, drop_multi_ticker_urls,
                                       trim_date_range)
from hc_sentiment.data.prices import PriceIndex

CAL = pd.bdate_range("2020-01-06", periods=30)


def meta(rows: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["row_id", "date", "ticker", "title", "url"]).assign(
        date=lambda d: pd.to_datetime(d["date"]))


# ------------------------------------------------------------------ filters
def test_data_multi_ticker_url_filter_drops_all_rows_of_shared_urls():
    df = meta([(0, "2020-01-07", "AAA", "t0", "http://x/1"),
               (1, "2020-01-07", "BBB", "t1", "http://x/1/"),   # same URL, other ticker
               (2, "2020-01-07", "AAA", "t2", "http://x/2"),
               (3, "2020-01-08", "AAA", "t3", "http://x/2"),    # same URL, same ticker: kept
               (4, "2020-01-08", "CCC", "t4", "")])
    out, rep = drop_multi_ticker_urls(df)
    assert out["row_id"].tolist() == [2, 3, 4]
    assert (rep["n_in"], rep["n_out"], rep["n_urls_multi_ticker"]) == (5, 3, 1)


def test_data_etf_filter_reasons():
    rows = [(i, "2020-01-07", "REAL", f"Company news {i}", f"u{i}") for i in range(12)]
    rows += [(100 + i, "2020-01-07", "FUNDX", f"Notable ETF Outflow Detected {i}", f"v{i}") for i in range(12)]
    rows += [(200, "2020-01-07", "SPY", "Index news", "w0"), (201, "2020-01-07", "NOPX", "No file", "w1")]
    rows += [(300 + i, "2020-01-07", "MIXED", "ETF mention" if i == 0 else f"News {i}", f"z{i}") for i in range(12)]
    out, rep = drop_etfs(meta(rows), {"REAL", "FUNDX", "SPY", "MIXED"})
    assert set(out["ticker"]) == {"REAL", "MIXED"}
    assert rep["rows_no_price_file"] == 1 and rep["rows_on_etf_list"] == 1
    assert rep["tickers_etf_title_heuristic"] == 1 and rep["n_out"] == 24


def prices_with_gap():
    n = 30
    frames = []
    for tk in ("SPY", "FULL", "GAP"):
        d = pd.DataFrame({"ticker": tk, "date": CAL, "open_adj": 1.0, "close_adj": 1.0})
        frames.append(d[d["date"] != CAL[11]] if tk == "GAP" else d)  # GAP lacks day 11
    return pd.concat(frames, ignore_index=True)


def test_data_price_window_filter_and_weekend_tdate():
    index = PriceIndex(prices_with_gap(), CAL)
    df = meta([(0, CAL[10], "FULL", "a", "u0"), (1, CAL[10], "GAP", "b", "u1"),   # t+1 missing
               (2, CAL[9] + pd.Timedelta(days=1), "FULL", "c", "u2"),                # Saturday
               (3, CAL[1], "FULL", "d", "u3"),                                        # t-2 before data
               (4, CAL[29], "FULL", "e", "u4"),                                       # t+1 beyond calendar
               (5, CAL[12], "GAP", "f", "u5")])                                       # t-1 missing? day 11 yes
    out, rep = drop_missing_prices(df, index, CAL)
    assert out["row_id"].tolist() == [0, 2]
    assert out["tdate"].tolist() == [CAL[10], CAL[10]]  # Saturday after Friday CAL[9] -> Monday CAL[10]
    assert rep["n_in"] == 6 and rep["n_out"] == 2 and rep["n_after_calendar_end"] == 0


def test_data_trim_date_range():
    df = meta([(0, "2016-12-30", "A", "t", "u"), (1, "2017-01-03", "A", "t", "u2")])
    out, rep = trim_date_range(df, "2017-01-01", "2023-12-31")
    assert out["row_id"].tolist() == [1] and rep["n_out"] == 1


# -------------------------------------------------------------------- dedup
WORDS = [f"w{i}" for i in range(300)]
BASE = " ".join(WORDS[:100])
NEAR = " ".join(WORDS[:50] + ["changed"] + WORDS[51:100])
OTHER = " ".join(WORDS[150:250])


def loader(texts: dict[int, str]):
    return lambda: [(np.array(list(texts)), list(texts.values()))]


def test_data_shingles_and_jaccard():
    a, b, c = shingle_hashes(BASE), shingle_hashes(NEAR), shingle_hashes(OTHER)
    assert jaccard(a, a) == 1.0 and jaccard(a, b) > 0.8 and jaccard(a, c) == 0.0


def test_data_dedup_exact_title_near_text_and_distinct():
    df = meta([
        (0, "2020-01-09", "AAA", "Same Headline!", "u0"),
        (1, "2020-01-08", "AAA", "same headline", "u1"),        # exact title (normalised), earlier
        (2, "2020-01-08", "AAA", "Another long title here", "u2"),  # near-duplicate text and title of row 3
        (3, "2020-01-08", "AAA", "Another long title here now", "u3"),
        (4, "2020-01-08", "AAA", "Unrelated story", "u4"),      # distinct text: kept
        (5, "2020-01-08", "BBB", "same headline", "u5"),        # other ticker: kept
        (6, "2020-01-14", "AAA", "Same headline", "u6"),        # 5 days later: kept
        (7, "2020-01-11", "AAA", "Another long title here now", "u7"),        # 3 days after row 3: kept
    ])
    texts = {0: OTHER + " a", 1: OTHER + " b", 2: BASE, 3: NEAR, 4: " ".join(WORDS[260:300]) + " zzz",
             5: BASE, 6: OTHER, 7: NEAR}
    out, rep = merge_near_duplicates(df, loader(texts))
    assert sorted(out["row_id"]) == [1, 2, 4, 5, 6, 7]
    assert out.set_index("row_id").loc[1, "n_merged"] == 2          # rows 0 and 1
    assert out.set_index("row_id").loc[1, "date"] == pd.Timestamp("2020-01-08")  # earliest date kept
    assert out.set_index("row_id").loc[2, "n_merged"] == 2          # rows 2 and 3 (text Jaccard)
    assert rep["n_in"] == 8 and rep["n_out"] == 6 and rep["rows_merged"] == 2
    assert rep["n_merge_groups"] == 2 and len(rep["examples"]) == 2
    assert {"kept_title", "merged_title"} <= set(rep["examples"][0])


def test_data_dedup_keeps_earliest_copy_regardless_of_row_order():
    df = meta([(0, "2020-01-09", "AAA", "Title", "u0"), (1, "2020-01-08", "AAA", "Title", "u1")])
    out, _ = merge_near_duplicates(df, loader({0: BASE, 1: BASE}))
    assert out["row_id"].tolist() == [1] and out["date"].iloc[0] == pd.Timestamp("2020-01-08")
    assert df.shape == (2, 5)  # input not mutated


# ---------------------------------------------------------------- vocabulary
def test_data_vocab_from_training_years_plus_lm_and_doc_len(tmp_path):
    texts = ["alpha beta gamma", "alpha beta delta", "alpha zeta zeta", "zeta zeta eta", "alpha the beta"]
    is_train = np.array([True, True, False, False, True])
    batches = lambda: [(np.arange(5), texts)]
    lm_csv = tmp_path / "lm.csv"
    lm_csv.write_text("Word,Negative,Positive\nBRAVO,2009,0\nALPHA,0,2009\n")
    vocab = build_vocab(batches, is_train, min_df=2, lm_words=read_lm_words(lm_csv))
    assert set(vocab) == {"alpha", "beta", "bravo"}  # zeta (df 2) only in test years; gamma df 1
    assert list(vocab.values()) == [0, 1, 2]
    X, dl = build_dtm(batches, vocab, 5)
    assert X.shape == (5, 3) and X.dtype == np.int32
    assert X.toarray()[0].tolist() == [1, 1, 0]
    assert dl.tolist() == [3, 3, 3, 3, 2]  # 'the' is a stopword; OOV words still counted
    assert read_lm_words(tmp_path / "missing.csv") == set()


def test_data_dtm_rows_follow_doc_id_not_batch_order():
    raw = lambda: [(np.array([10, 20]), ["beta beta", "alpha"]), (np.array([30]), ["alpha beta"])]
    row_to_doc = pd.Series([2, 0, 1], index=[10, 20, 30])  # row 10 -> doc 2, row 20 -> doc 0 ...
    src = doc_batches_from_raw(raw, row_to_doc)
    X, dl = build_dtm(src, {"alpha": 0, "beta": 1}, 3)
    assert X.toarray().tolist() == [[1, 0], [1, 1], [0, 2]] and dl.tolist() == [1, 2, 2]


def test_drop_mistagged_and_market_wraps():
    import pandas as pd
    from hc_sentiment.data.filters import drop_mistagged
    df = pd.DataFrame({
        "ticker": ["AAL", "HSTM", "BRK.B", "FL", "IBM", "X"],
        "title": ["Delta (DAL) Beats Estimates", "HealthStream (HSTM) Beats Q1 Earnings",
                  "Berkshire (BRK-B) Rises", "US STOCKS-Nasdaq rises", "IBM Profit Falls (UPDATE)",
                  "Ex-Dividend Reminder: Foo (NASDAQ:FOO) and Bar (BAR)"],
    })
    out, rep = drop_mistagged(df)
    assert list(out["ticker"]) == ["HSTM", "BRK.B", "IBM"]
    assert rep["n_mistagged"] == 2 and rep["n_market_wrap"] == 1


def test_template_articles_with_different_titles_not_merged():
    import numpy as np
    from hc_sentiment.data.dedup import _similar_titles, normalise_title
    titles = np.array([normalise_title(t) for t in [
        "Stocks Set to Open Lower", "Stocks Set to Open Higher",
        "Agilent Reaches Analyst Target Price", "Agilent Reaches Analyst Target Price Again"]])
    ci, cj = np.array([0, 2]), np.array([1, 3])
    assert list(_similar_titles(titles, ci, cj, np.array([True, True]))) == [False, True]
