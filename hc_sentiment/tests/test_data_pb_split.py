import pandas as pd

from hc_sentiment.data.pb_split import make_pb_splits


def test_splits_disjoint_stratified_and_drop_neutral():
    pb = pd.DataFrame({"sentence": [f"s{i}" for i in range(300)],
                       "label": ["positive"] * 140 + ["negative"] * 60 + ["neutral"] * 100})
    s = make_pb_splits(pb)
    assert len(s) == 200 and s["sentence_id"].is_unique
    assert s["split"].value_counts().to_dict() == {"train": 140, "test": 40, "val": 20}
    for _, g in s.groupby("split"):
        assert abs(g["label"].mean() - 0.7) < 0.03
    assert make_pb_splits(pb).equals(s)
