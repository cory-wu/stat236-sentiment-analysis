import pandas as pd

from hc_sentiment.data.price_events import is_price_event


def test_data_price_event_titles_flagged_news_kept():
    flagged = ["Agilent Technologies Reaches Analyst Target Price", "ADBE Crosses Above Average Analyst Target",
               "AFLAC Enters Oversold Territory", "AAL Crosses Below Key Moving Average Level",
               "Why Trivago N.V. Stock Jumped Again Today", "Alcoa Is Now Oversold (AA)",
               "Low Market Mover: Foo", "Shares of Foo Popped Today on Bar", "AGNC Crosses Above 200 DMA",
               "Foo Hits New 52-Week High"]
    kept = ["HealthStream (HSTM) Beats Q1 Earnings Estimates", "Host Hotels Beats on Both Lines - Analyst Blog",
            "Wolfe Research Initiates Coverage of Agilent Technologies (A) with Outperform Recommendation",
            "Foot Locker (FL) to Post Q1 Earnings: Key Things to Note", "IBM Profit Falls as Revenue Declines",
            "Interesting A Put And Call Options For August 2024", "Daily Upgrade Report"]
    assert is_price_event(pd.Series(flagged)).all()
    assert not is_price_event(pd.Series(kept)).any()
