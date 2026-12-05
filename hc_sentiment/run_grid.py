"""Grid comparison (design: DESIGN.md).

  python3 hc_sentiment/run_grid.py words      fit GI, LM, HC (returns, PhraseBank), SESTM (+ sign-only)
                                              on the window DTM; learning curve for HC and SESTM
  python3 hc_sentiment/run_grid.py evaluate   add the GPU outputs (fine-tunes, return heads, Qwen),
                                              then every table in DESIGN.md 5.1-5.3

Sample: windows outside price-event articles. Train 2017-21 (tune: fit 2017-20, validate 2021),
test 2022-23. Outputs in RESULTS/grid.
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hc_sentiment import config  # noqa: E402
from hc_sentiment.data.text import count_matrix  # noqa: E402
from hc_sentiment.methods import dictionaries as dic  # noqa: E402
from hc_sentiment.methods import hc as hcm  # noqa: E402
from hc_sentiment.methods import sestm  # noqa: E402
from hc_sentiment.methods.sestm import within_day_auc_point  # noqa: E402

WIN = config.PROCESSED / "window"
POD = config.DATA_ROOT / "pod" / "out"
OUT = config.RESULTS / "grid"
SEED = config.SEED
N_BOOT = 1000
LC_SIZES = (10_000, 50_000)
HC_MIN_RET, HC_MIN_PB = 20, 5


def say(msg: str) -> None:
    print(f"[run_grid {time.strftime('%H:%M:%S')}] {msg}", flush=True)


@dataclass(frozen=True)
class Data:
    X: sp.csr_matrix            # rows aligned with docs
    docs: pd.DataFrame          # doc_id, tdate, year, y, ret_lbl, day
    vocab: dict[str, int]

    def rows(self, years) -> np.ndarray:
        return np.flatnonzero(self.docs["year"].isin(list(years)).to_numpy())

    def part(self, years):
        r = self.rows(years)
        d = self.docs.iloc[r]
        return self.X[r], d["y"].to_numpy().astype(np.int8), d["ret_lbl"].to_numpy(), d["day"].to_numpy()


def load() -> Data:
    w = pd.read_parquet(WIN / "windows.parquet", columns=["doc_id", "tdate", "year", "y", "ret_lbl", "price_event"])
    X = sp.load_npz(WIN / "dtm.npz").tocsr()
    keep = np.flatnonzero(~w["price_event"].to_numpy())
    d = w.iloc[keep].drop(columns="price_event").reset_index(drop=True)
    d["day"] = np.unique(pd.to_datetime(d["tdate"]).to_numpy(), return_inverse=True)[1]
    return Data(X[keep], d, json.loads((WIN / "vocab.json").read_text()))


def pb_counts(vocab: dict[str, int]) -> tuple[pd.DataFrame, sp.csr_matrix]:
    pb = pd.read_parquet(WIN / "pb_splits.parquet")
    X, _ = count_matrix(pb["sentence"].tolist(), vocab)
    return pb, X


# ---------------------------------------------------------------- word methods

def fit_words(data: Data) -> tuple[dict, dict]:
    """Return (weights or models per method, info)."""
    V = len(data.vocab)
    gp, gn, both = dic.gi_wordlists(config.RAW / "gi" / "HIV-4.csv")
    lp, ln = dic.lm_wordlists(config.LM_CSV)
    m = {"Harvard GI": dic.signed_weights(data.vocab, gp, gn), "LM": dic.signed_weights(data.vocab, lp, ln)}
    Xtr, ytr, rtr, dtr = data.part(config.TRAIN_YEARS)
    say(f"HC on returns: {Xtr.shape[0]} training windows")
    hcr = hcm.fit_hc(Xtr, ytr, days=dtr, min_count=HC_MIN_RET, weight="sign", calibrate=True)
    m["HC, returns"] = _dense(hcr, V)
    pb, Xpb = pb_counts(data.vocab)
    tr = (pb["split"] == "train").to_numpy()
    hcp = hcm.fit_hc(Xpb[tr], pb["label"].to_numpy()[tr].astype(np.int8), days=None, min_count=HC_MIN_PB,
                     weight="sign", calibrate=False)
    m["HC, PhraseBank"] = _dense(hcp, V)
    del Xtr
    fit_y = [y for y in config.TRAIN_YEARS if y != config.VALID_YEAR]
    Xa, ya, ra, _ = data.part(fit_y)
    Xv, yv, rv, dv = data.part([config.VALID_YEAR])
    say("SESTM tuning (validation within-day AUC)")
    m["SESTM"], table = sestm.sestm_tune(Xa, ya, ra, Xv, yv, ret_va=rv, criterion="wd_auc", days_va=dv)
    m["SESTM, sign only"], table_s = sestm.sestm_tune(Xa, ya, ya.astype(float), Xv, yv, ret_va=yv.astype(float),
                                                      criterion="wd_auc", days_va=dv)
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "tuning_sestm.csv", index=False)
    table_s.to_csv(OUT / "tuning_sestm_sign_only.csv", index=False)
    info = {"gi_pos": len(gp), "gi_neg": len(gn), "gi_dropped_both": both,
            "lm_pos_in_vocab": int((m["LM"] > 0).sum()), "lm_neg_in_vocab": int((m["LM"] < 0).sum()),
            "hc_returns_words": int(len(hcr.words)), "hc_returns_tested": hcr.n_tested,
            "hc_pb_words": int(len(hcp.words)), "hc_pb_tested": hcp.n_tested,
            "sestm_best": table.iloc[0].to_dict(), "sestm_sign_best": table_s.iloc[0].to_dict()}
    return m, info


def _dense(d: hcm.HCDictionary, V: int) -> np.ndarray:
    w = np.zeros(V)
    w[d.words] = d.weights
    return w


def score_words(m: dict, X: sp.csr_matrix) -> dict[str, np.ndarray]:
    return {k: (sestm.sestm_score(X, v) if isinstance(v, sestm.SESTMModel) else dic.list_score(X, v))
            for k, v in m.items()}


def learning_curve_words(data: Data, m: dict) -> pd.DataFrame:
    """HC and SESTM refit on nested random subsets of the training windows (SESTM keeps its
    tuned words-per-side, kappa quantile and lambda). Test = the main test set."""
    Xtr, ytr, rtr, dtr = data.part(config.TRAIN_YEARS)
    Xte, yte, _, dte = data.part(config.TEST_YEARS)
    perm = np.random.default_rng(SEED).permutation(Xtr.shape[0])
    best = pd.read_csv(OUT / "tuning_sestm.csv").iloc[0]
    rows = []
    for n in LC_SIZES:
        idx = np.sort(perm[:n])
        X, y, r, dd = Xtr[idx], ytr[idx], rtr[idx], dtr[idx]
        h = hcm.fit_hc(X, y, days=dd, min_count=HC_MIN_RET, weight="sign", calibrate=True)
        st = sestm.screen.word_stats(X, y)
        kappa = sestm._kappa_from_quantile(st, best["kappa_q"])
        ap, am = sestm.alphas_for_top(st, kappa, int(best["n_each"]))
        words = sestm.sestm_screen(st, ap, am, kappa)
        s_model = sestm.sestm_fit(X, y, r, words, ap, am, kappa, float(best["lam"]))
        for name, s in (("HC, returns", hcm.hc_score(Xte, h)), ("SESTM", sestm.sestm_score(Xte, s_model))):
            rows.append({"method": name, "n_train": n, "auc_within_day": within_day_auc_point(s, yte, dte)})
        say(f"learning curve n={n} done")
    return pd.DataFrame(rows)


def cmd_words() -> None:
    data = load()
    say(f"sample: {len(data.docs)} windows, vocab {len(data.vocab)}")
    m, info = fit_words(data)
    r = data.rows(config.TEST_YEARS)
    sc = score_words(m, data.X[r])
    pd.DataFrame({"doc_id": data.docs["doc_id"].to_numpy()[r], **sc}).to_parquet(OUT / "scores_words.parquet")
    pb, Xpb = pb_counts(data.vocab)
    te = (pb["split"] == "test").to_numpy()
    pd.DataFrame({"sentence_id": pb["sentence_id"].to_numpy()[te], **score_words(m, Xpb[te])}).to_parquet(
        OUT / "pb_scores_words.parquet")
    learning_curve_words(data, m).to_csv(OUT / "learning_curve_words.csv", index=False)
    (OUT / "info_words.json").write_text(json.dumps(info, indent=2, default=float))
    say(f"words done: {json.dumps(info, default=float)[:600]}")


# ---------------------------------------------------------------- GPU outputs

ENC = ("bert", "finbert")
HEAD_C = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
CELLS = {  # method -> (prior row, supervision column)
    "Harvard GI": ("General", "None"), "Qwen2.5-3B, prompted": ("General", "None"),
    "BERT, PhraseBank": ("General", "Human labels"), "BERT, returns": ("General", "Returns"),
    "LM": ("Finance", "None"), "FinBERT, PhraseBank": ("Finance", "Human labels"),
    "FinBERT, returns": ("Finance", "Returns"),
    "HC, PhraseBank": ("Task data only", "Human labels"), "HC, returns": ("Task data only", "Returns"),
    "SESTM": ("Task data only", "Returns")}
LABEL = {"bert": "BERT", "finbert": "FinBERT"}
CONTRASTS = [("S1", "BERT, returns", "BERT, PhraseBank"), ("S2", "FinBERT, returns", "FinBERT, PhraseBank"),
             ("S3", "HC, returns", "HC, PhraseBank"), ("P1", "FinBERT, PhraseBank", "BERT, PhraseBank"),
             ("P2", "FinBERT, returns", "BERT, returns"), ("P3", "LM", "Harvard GI"), ("M1", "SESTM", "HC, returns")]


def load_emb(name: str, tag: str = "") -> pd.DataFrame | tuple[np.ndarray, np.ndarray]:
    files = sorted(POD.glob(f"emb_{name}{tag}_[0-9][0-9][0-9].npy"))
    E = np.concatenate([np.load(f) for f in files]).astype(np.float32)
    ids = np.load(POD / f"emb_{name}{tag}_doc_ids.npy")
    if len(ids) != len(E):
        raise ValueError(f"emb {name}{tag}: {len(E)} rows for {len(ids)} ids (missing chunks?)")
    return ids, E


def fit_heads(data: Data) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Logistic head per encoder: C chosen on 2021 within-day AUC (fit 2017-20), refit on 2017-21.
    Returns ({method: test scores}, tuning table, learning curve)."""
    from sklearn.linear_model import LogisticRegression

    d = data.docs
    test_scores, tune_rows, lc_rows = {}, [], []
    for name in ENC:
        ids, E = load_emb(name)
        pos = pd.Series(np.arange(len(ids)), index=ids).reindex(d["doc_id"]).to_numpy()
        if np.isnan(pos).any():
            raise ValueError(f"emb {name}: {int(np.isnan(pos).sum())} documents missing")
        E = E[pos.astype(int)]
        tr, fit, va, te = (d["year"].isin(list(ys)).to_numpy() for ys in (
            config.TRAIN_YEARS, [y for y in config.TRAIN_YEARS if y != config.VALID_YEAR], [config.VALID_YEAR],
            config.TEST_YEARS))
        mu, sd = E[tr].mean(0), E[tr].std(0) + 1e-6
        Z = (E - mu) / sd
        del E
        y, day = d["y"].to_numpy(), d["day"].to_numpy()
        best = (-1.0, None)
        for C in HEAD_C:
            h = LogisticRegression(C=C, max_iter=500).fit(Z[fit], y[fit])
            wd = within_day_auc_point(h.decision_function(Z[va]), y[va], day[va])
            tune_rows.append({"encoder": name, "C": C, "val_wd_auc": wd})
            say(f"head {name} C={C}: validation within-day AUC {wd:.4f}")
            best = max(best, (wd, C), key=lambda t: t[0])
        h = LogisticRegression(C=best[1], max_iter=500).fit(Z[tr], y[tr])
        test_scores[f"{LABEL[name]}, returns"] = (d["doc_id"].to_numpy()[te], h.decision_function(Z[te]))
        pid, PE = load_emb(name, "_pb")
        test_scores[f"_pb {LABEL[name]}, returns"] = (-pid - 1, h.decision_function((PE - mu) / sd))
        perm = np.random.default_rng(SEED).permutation(np.flatnonzero(tr))
        for n in LC_SIZES:
            idx = np.sort(perm[:n])
            hn = LogisticRegression(C=best[1], max_iter=500).fit(Z[idx], y[idx])
            lc_rows.append({"method": f"{LABEL[name]}, returns", "n_train": n,
                            "auc_within_day": within_day_auc_point(hn.decision_function(Z[te]), y[te], day[te])})
        del Z
    return test_scores, pd.DataFrame(tune_rows), pd.DataFrame(lc_rows)


def qwen_scores(tag: str = "") -> pd.DataFrame:
    q = pd.concat([pd.read_parquet(f) for f in sorted(POD.glob(f"qwen{tag}_[0-9][0-9][0-9].parquet"))])
    tot = q["p_yes"] + q["p_no"] + q["p_unk"]
    return q.assign(score=(q["p_yes"] - q["p_no"]) / tot,
                    answer=np.select([(q["p_yes"] >= q["p_no"]) & (q["p_yes"] >= q["p_unk"]),
                                      q["p_no"] >= q["p_unk"]], ["YES", "NO"], "UNKNOWN"))


# ---------------------------------------------------------------- evaluation

def day_parts(score: np.ndarray, y: np.ndarray, day: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-day (U_d, P_d) of the within-day AUC, days in sorted order."""
    df = pd.DataFrame({"s": score, "y": y, "d": day})
    df["r"] = df.groupby("d")["s"].rank(method="average")
    g = df.groupby("d")
    npos = g["y"].sum().to_numpy(float)
    ntot = g["y"].size().to_numpy(float)
    rpos = df[df["y"] == 1].groupby("d")["r"].sum().reindex(g.size().index, fill_value=0.0).to_numpy()
    return rpos - npos * (npos + 1) / 2, npos * (ntot - npos)


def evaluate(scores: pd.DataFrame, y: np.ndarray, day: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    from hc_sentiment.evaluation.metrics import auc, auc_ci_by_day, coverage

    W = np.random.default_rng(SEED).multinomial(len(np.unique(day)), np.full(len(np.unique(day)),
                                                1.0 / len(np.unique(day))), size=N_BOOT).astype(float)
    parts, rows = {}, []
    for k in CELLS:
        s = scores[k].to_numpy(float)
        U, P = day_parts(s, y, day)
        parts[k] = (U, P)
        boots = (W @ U) / (W @ P)
        a, alo, ahi = auc_ci_by_day(s, y, day, N_BOOT, SEED)
        rows.append({"method": k, "prior": CELLS[k][0], "supervision": CELLS[k][1],
                     "auc_within_day": U.sum() / P.sum(), "wd_ci_lo": np.percentile(boots, 2.5),
                     "wd_ci_hi": np.percentile(boots, 97.5), "auc": a, "ci_lo": alo, "ci_hi": ahi,
                     "coverage": coverage(s), "modal_tie_share": float(pd.Series(s).value_counts(normalize=True).iloc[0])})
    crows = []
    for cid, a, b in CONTRASTS:
        (Ua, Pa), (Ub, _) = parts[a], parts[b]
        dd = (W @ Ua - W @ Ub) / (W @ Pa)
        est = (Ua.sum() - Ub.sum()) / Pa.sum()
        p = min(1.0, max(2 * min(np.mean(dd <= 0), np.mean(dd >= 0)), 1 / (N_BOOT + 1)))
        crows.append({"id": cid, "a": a, "b": b, "diff": est, "ci_lo": np.percentile(dd, 2.5),
                      "ci_hi": np.percentile(dd, 97.5), "p": p})
    c = pd.DataFrame(crows)
    order = np.argsort(c["p"].to_numpy())
    holm = np.maximum.accumulate([min(1.0, (len(c) - i) * c["p"].iloc[j]) for i, j in enumerate(order)])
    c.loc[c.index[order], "p_holm"] = holm
    return pd.DataFrame(rows), c


def grid_tex(res: pd.DataFrame) -> str:
    cell = {}
    for _, r in res.iterrows():
        cell.setdefault((r["prior"], r["supervision"]), []).append(
            f"{r['method'].split(',')[0]} {r['auc_within_day']:.3f} ({r['wd_ci_lo']:.3f}, {r['wd_ci_hi']:.3f})")
    lines = [r"\begin{tabular}{@{}p{2.2cm}p{4.2cm}p{4.2cm}p{4.2cm}@{}}", r"\toprule", r"Prior & None & Human labels & Returns \\", r"\midrule"]
    for prior in ("General", "Finance", "Task data only"):
        cs = [r" \newline ".join(cell.get((prior, sup), ["---"])) for sup in ("None", "Human labels", "Returns")]
        lines.append(f"{prior} & " + " & ".join(cs) + r" \\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}"]) + "\n"


def cmd_evaluate() -> None:
    data = load()
    d = data.docs
    te = d["year"].isin(list(config.TEST_YEARS)).to_numpy()
    base = d.loc[te, ["doc_id", "y", "day"]].reset_index(drop=True)
    sc = base.merge(pd.read_parquet(OUT / "scores_words.parquet"), on="doc_id", how="left")
    for n in ENC:
        sc = sc.merge(pd.read_parquet(POD / f"ft_{n}.parquet").rename(columns={"score": f"{LABEL[n]}, PhraseBank"}),
                      on="doc_id", how="left")
    heads, head_tune, lc_heads = fit_heads(data)
    for k, (ids, s) in heads.items():
        if not k.startswith("_pb"):
            sc = sc.merge(pd.DataFrame({"doc_id": ids, k: s}), on="doc_id", how="left")
    q = qwen_scores()
    sc = sc.merge(q[["doc_id", "score"]].rename(columns={"score": "Qwen2.5-3B, prompted"}), on="doc_id", how="left")
    miss = sc[list(CELLS)].isna().sum()
    if miss.any():
        raise ValueError(f"missing test scores: {miss[miss > 0].to_dict()}")
    sc.to_parquet(OUT / "scores.parquet")
    res, con = evaluate(sc, sc["y"].to_numpy(), sc["day"].to_numpy())
    res.to_csv(OUT / "grid_auc.csv", index=False)
    con.to_csv(OUT / "contrasts.csv", index=False)
    head_tune.to_csv(OUT / "tuning_heads.csv", index=False)
    pd.concat([pd.read_csv(OUT / "learning_curve_words.csv"), lc_heads,
               res.loc[res["method"].isin(["HC, returns", "SESTM", "BERT, returns", "FinBERT, returns"]),
                       ["method", "auc_within_day"]].assign(n_train=int((d["year"].isin(list(config.TRAIN_YEARS))).sum()))]
              ).to_csv(OUT / "learning_curve.csv", index=False)
    phrasebank_table(heads).to_csv(OUT / "phrasebank_test.csv", index=False)
    (OUT / "grid_table.tex").write_text(grid_tex(res))
    (OUT / "qwen_answers.json").write_text(json.dumps(q["answer"].value_counts(normalize=True).to_dict(), indent=2))
    say("\n" + res[["method", "auc_within_day", "wd_ci_lo", "wd_ci_hi", "auc", "coverage"]].round(4).to_string())
    say("\n" + con.round(4).to_string())


def phrasebank_table(heads: dict) -> pd.DataFrame:
    from hc_sentiment.evaluation.metrics import auc

    pb = pd.read_parquet(WIN / "pb_splits.parquet")
    pb = pb[pb["split"] == "test"][["sentence_id", "label"]]
    s = pb.merge(pd.read_parquet(OUT / "pb_scores_words.parquet"), on="sentence_id")
    for n in ENC:
        s = s.merge(pd.read_parquet(POD / f"pb_ft_{n}.parquet").rename(columns={"score": f"{LABEL[n]}, PhraseBank"}),
                    on="sentence_id")
    for k, (ids, v) in heads.items():
        if k.startswith("_pb"):
            s = s.merge(pd.DataFrame({"sentence_id": ids, k[4:]: v}), on="sentence_id")
    qp = qwen_scores("_pb").assign(sentence_id=lambda x: -x["doc_id"] - 1)
    s = s.merge(qp[["sentence_id", "score"]].rename(columns={"score": "Qwen2.5-3B, prompted"}), on="sentence_id")
    return pd.DataFrame([{"method": k, "pb_test_auc": auc(s[k].to_numpy(float), s["label"].to_numpy()),
                          "n": len(s)} for k in CELLS if k in s])


if __name__ == "__main__":
    {"words": cmd_words, "evaluate": cmd_evaluate}[sys.argv[1]]()
