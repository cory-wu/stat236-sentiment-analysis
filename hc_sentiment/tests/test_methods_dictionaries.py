import numpy as np
import pandas as pd
import scipy.sparse as sp

from hc_sentiment.methods import dictionaries as dic


def test_gi_wordlists_strips_senses_and_drops_both(tmp_path):
    p = tmp_path / "gi.csv"
    pd.DataFrame({"Entry": ["GOOD", "CHARGE#1", "CHARGE#2", "BAD", "TABLE"],
                  "Positiv": ["Positiv", "Positiv", None, None, None],
                  "Negativ": [None, None, "Negativ", "Negativ", None]}).to_csv(p, index=False)
    pos, neg, both = dic.gi_wordlists(p)
    assert pos == {"good"} and neg == {"bad"} and both == 1


def test_list_score_shared_rule():
    vocab = {"good": 0, "bad": 1, "the": 2}
    w = dic.signed_weights(vocab, frozenset({"good"}), frozenset({"bad"}))
    X = sp.csr_matrix(np.array([[3, 1, 9], [0, 2, 1], [0, 0, 5]]))
    np.testing.assert_allclose(dic.list_score(X, w), [0.5, -1.0, 0.0])
    # real-valued weights are reduced to signs
    np.testing.assert_allclose(dic.list_score(X, w * 7.0), [0.5, -1.0, 0.0])
