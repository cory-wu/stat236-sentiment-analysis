"""The 2x2 ablation: which words (HC vs SESTM screen) x how to score (count vs likelihood)."""
from __future__ import annotations

import numpy as np

from hc_sentiment.methods import hc as hcmod
from hc_sentiment.methods import screen, sestm


def hc_words_sestm_scorer(X, y, ret: np.ndarray, hc: hcmod.HCDictionary, lam: float
                          ) -> sestm.SESTMModel:
    """SESTM's O estimate and penalised likelihood restricted to HC's selected words."""
    return sestm.sestm_fit(X, y, ret, hc.words, kappa=0, lam=lam)


def sestm_words_count_scorer(model: sestm.SESTMModel, stats: screen.WordStats) -> hcmod.HCDictionary:
    """Sign-weighted count score on SESTM's words; sign(z_j) comes from the training word stats.

    Score it with ``hc.hc_score``. threshold_p / hc_max are NaN (no HC threshold was used).
    """
    words = np.asarray(model.words, dtype=np.int64)
    return hcmod.HCDictionary(words=words, weights=np.sign(stats.z[words]), threshold_p=float("nan"),
                              hc_max=float("nan"), i_star=int(len(words)), n_tested=int(len(stats.n)),
                              weight_kind="sign")
