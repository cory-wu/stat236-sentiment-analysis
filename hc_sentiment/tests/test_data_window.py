"""Tests for the common text window (data/window.py)."""
import pandas as pd
import pytest

from hc_sentiment.data import window

tok_mod = pytest.importorskip("transformers")


@pytest.fixture(scope="module")
def tok():
    try:
        return tok_mod.AutoTokenizer.from_pretrained(window.TOKENIZER_NAME)
    except Exception:  # offline
        pytest.skip("bert-base-uncased tokenizer not available")


def test_join_title_body():
    assert window.join_title_body(" T ", " b ") == "T\nb"
    assert window.join_title_body("", "b") == "b"


def test_short_text_kept_whole(tok):
    w, n, c = window.cut_windows(["Apple beats estimates.\nShares rose."], tok)
    assert w[0] == "Apple beats estimates.\nShares rose."
    assert n[0] < 510 and not c[0]


def test_long_text_cut_at_limit_and_starts_with_title(tok):
    text = "Title here\n" + " ".join(f"word{i}" for i in range(3000))
    w, n, c = window.cut_windows([text], tok)
    assert w[0].startswith("Title here\n")
    assert n[0] == 510
    assert len(tok(w[0])["input_ids"]) <= 512          # with [CLS], [SEP]
    assert len(tok(w[0])["input_ids"]) >= 505           # cut is at the limit, not well before


def test_build_windows_aligns_and_checks_missing(tok):
    docs = pd.DataFrame({"doc_id": [0, 1], "row_id": [10, 11], "title": ["A", "B"]})
    batches = [pd.DataFrame({"row_id": [11, 99], "text": ["bee", "x"]}),
               pd.DataFrame({"row_id": [10], "text": ["ay"]})]
    out = window.build_windows(docs, batches, tok)
    assert out["doc_id"].tolist() == [0, 1]
    assert out["window_text"].tolist() == ["A\nay", "B\nbee"]
    with pytest.raises(ValueError):
        window.build_windows(docs, batches[:1], tok)
