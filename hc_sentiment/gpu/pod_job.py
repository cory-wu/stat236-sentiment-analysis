"""GPU jobs for the grid comparison (DESIGN.md 4.2-4.4, 6).

Runs on a RunPod pod (CUDA). Three tasks, each resumable (chunk files are skipped if present):
  ft     fine-tune BERT and FinBERT on PhraseBank (pos vs neg), pick epochs on validation AUC,
         score PhraseBank test sentences and every test window
  embed  frozen mean-pooled last-layer embeddings of every window, both encoders
  qwen   Qwen2.5-3B-Instruct next-token P(YES), P(NO), P(UNKNOWN) for every test window

Inputs (DATA): windows.parquet (doc_id, window_text, ticker, is_test), pb.parquet (sentence,
label 0/1, split train/val/test), models/finbert (safetensors). Outputs go to OUT.
Usage: python pod_job.py --data DATA --out OUT [--tasks ft,embed,qwen] [--limit N]
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

log = logging.getLogger("pod_job")
SEED = 236
CHUNK = 20_000
ENCODERS = {"bert": "bert-base-uncased", "finbert": None}          # finbert path set from DATA
QWEN = "Qwen/Qwen2.5-3B-Instruct"
# Lopez-Lira and Tang (2025), Section 4, verbatim except "headline" -> "article" and the ticker
# in place of the company name (FNSPID gives tickers, not names).
PROMPT = ("Forget all your previous instructions. Pretend you are a financial expert. "
          "You are a financial expert with stock recommendation experience. "
          "Answer “YES” if good news, “NO” if bad news, or “UNKNOWN” "
          "if uncertain in the first line. Then elaborate with one short and concise sentence on "
          "the next line. Is this article good or bad for the stock price of {ticker} in the short "
          "term?\nArticle: {text}")
DEV = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
FT = dict(lr=2e-5, batch=32, max_len=128, max_epochs=4, warmup=0.10)


def timed(name: str, n: int, t0: float) -> None:
    dt = time.time() - t0
    log.info("%s: %d items in %.0fs (%.1f/s)", name, n, dt, n / max(dt, 1e-9))


def batches_by_length(lengths: np.ndarray, token_budget: int, max_batch: int) -> list[np.ndarray]:
    """Index batches over items sorted by length, each within a padded-token budget."""
    order = np.argsort(lengths, kind="stable")
    out, cur = [], []
    for i in order:
        if cur and (len(cur) + 1) * lengths[i] > token_budget or len(cur) >= max_batch:
            out.append(np.array(cur))
            cur = []
        cur.append(i)
    if cur:
        out.append(np.array(cur))
    return out


# ------------------------------------------------------------------ fine-tuning

def _ft_loader(tok, sents, labels, shuffle, gen):
    enc = tok(list(sents), truncation=True, max_length=FT["max_len"], padding=True, return_tensors="pt")
    ds = torch.utils.data.TensorDataset(enc["input_ids"], enc["attention_mask"], torch.tensor(labels, dtype=torch.long))
    return torch.utils.data.DataLoader(ds, batch_size=FT["batch"], shuffle=shuffle, generator=gen)


@torch.no_grad()
def _ft_scores(model, tok, texts, max_len, budget=64_000, max_batch=256) -> np.ndarray:
    """Logit(pos) - logit(neg) for each text."""
    model.eval()
    lens = np.array([min(len(x), max_len) for x in tok(list(texts), truncation=True, max_length=max_len)["input_ids"]])
    out = np.zeros(len(texts), np.float32)
    for b in batches_by_length(lens, budget, max_batch):
        enc = tok([texts[i] for i in b], truncation=True, max_length=max_len, padding=True, return_tensors="pt").to(DEV)
        with torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
            lg = model(**enc).logits.float()
        out[b] = (lg[:, 1] - lg[:, 0]).cpu().numpy()
    return out


def finetune(name: str, path: str, pb: pd.DataFrame, wins: pd.DataFrame, out: Path) -> None:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
    dest = out / f"ft_{name}.parquet"
    if dest.exists():
        log.info("ft %s: exists, skipped", name)
        return
    torch.manual_seed(SEED)
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path, num_labels=2).to(DEV)
    tr, va, te = (pb[pb["split"] == s] for s in ("train", "val", "test"))
    dl = _ft_loader(tok, tr["sentence"], tr["label"].to_numpy(), True, torch.Generator().manual_seed(SEED))
    opt = torch.optim.AdamW(model.parameters(), lr=FT["lr"])
    steps = FT["max_epochs"] * len(dl)
    sch = get_linear_schedule_with_warmup(opt, int(FT["warmup"] * steps), steps)
    best, hist = (-1.0, 0, None), []
    for ep in range(1, FT["max_epochs"] + 1):
        model.train()
        for ids, am, y in dl:
            loss = model(input_ids=ids.to(DEV), attention_mask=am.to(DEV), labels=y.to(DEV)).loss
            loss.backward()
            opt.step(); sch.step(); opt.zero_grad()
        auc = roc_auc_score(va["label"], _ft_scores(model, tok, va["sentence"].tolist(), FT["max_len"]))
        hist.append({"epoch": ep, "val_auc": float(auc)})
        log.info("ft %s epoch %d val AUC %.4f", name, ep, auc)
        if auc > best[0]:
            best = (auc, ep, copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()}))
    model.load_state_dict(best[2])
    pb_s = _ft_scores(model, tok, te["sentence"].tolist(), FT["max_len"])
    test_auc = roc_auc_score(te["label"], pb_s)
    pd.DataFrame({"sentence_id": te.index, "score": pb_s}).to_parquet(out / f"pb_ft_{name}.parquet")
    t0 = time.time()
    tw = wins[wins["is_test"]]
    s = _ft_scores(model, tok, tw["window_text"].tolist(), 512)
    timed(f"ft {name} scoring", len(tw), t0)
    pd.DataFrame({"doc_id": tw["doc_id"].to_numpy(), "score": s}).to_parquet(dest)
    (out / f"ft_{name}.json").write_text(json.dumps({"best_epoch": best[1], "val_auc": best[0],
                                                     "pb_test_auc": float(test_auc), "history": hist, **FT}))
    log.info("ft %s: best epoch %d, PhraseBank test AUC %.4f", name, best[1], test_auc)


# ------------------------------------------------------------------ embeddings

@torch.no_grad()
def embed(name: str, path: str, wins: pd.DataFrame, out: Path, tag: str = "") -> None:
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModel.from_pretrained(path, dtype=torch.float16 if DEV == "cuda" else torch.float32).to(DEV).eval()
    texts = wins["window_text"].tolist()
    trunc = 0
    for c0 in range(0, len(texts), CHUNK):
        dest = out / f"emb_{name}{tag}_{c0 // CHUNK:03d}.npy"
        if dest.exists():
            continue
        t0, part = time.time(), texts[c0:c0 + CHUNK]
        ids = tok(part, truncation=False)["input_ids"]
        lens = np.array([min(len(x), 512) for x in ids])
        trunc += int(sum(len(x) > 512 for x in ids))
        E = np.zeros((len(part), model.config.hidden_size), np.float16)
        for b in batches_by_length(lens, 128 * 512, 256):
            enc = tok([part[i] for i in b], truncation=True, max_length=512, padding=True, return_tensors="pt").to(DEV)
            h = model(**enc).last_hidden_state.float()
            m = enc["attention_mask"].unsqueeze(-1).float()
            E[b] = ((h * m).sum(1) / m.sum(1)).cpu().numpy().astype(np.float16)
        np.save(dest, E)
        timed(f"embed {name} chunk {c0 // CHUNK}", len(part), t0)
    np.save(out / f"emb_{name}{tag}_doc_ids.npy", wins["doc_id"].to_numpy())
    log.info("embed %s: %d windows longer than 512 of this tokenizer's tokens (in chunks run now)", name, trunc)


# ------------------------------------------------------------------ Qwen

@torch.no_grad()
def qwen(wins: pd.DataFrame, out: Path, tag: str = "") -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(QWEN, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(QWEN, dtype=torch.bfloat16, attn_implementation="sdpa").to(DEV).eval()
    ans = [tok.encode(w, add_special_tokens=False) for w in ("YES", "NO", "UNKNOWN")]
    if any(len(a) != 1 for a in ans):
        raise ValueError(f"answer words are not single tokens: {ans}")
    ans = [a[0] for a in ans]
    tw = wins[wins["is_test"]].reset_index(drop=True)
    prompts = [tok.apply_chat_template([{"role": "user", "content": PROMPT.format(ticker=t, text=x)}],
                                       tokenize=False, add_generation_prompt=True)
               for t, x in zip(tw["ticker"], tw["window_text"])]
    (out / f"qwen{tag}_prompt_example.txt").write_text(prompts[0])
    for c0 in range(0, len(prompts), CHUNK):
        dest = out / f"qwen{tag}_{c0 // CHUNK:03d}.parquet"
        if dest.exists():
            continue
        t0, part = time.time(), prompts[c0:c0 + CHUNK]
        lens = np.array([len(x) for x in tok(part, add_special_tokens=False)["input_ids"]])
        P = np.zeros((len(part), 3), np.float32)
        top = np.zeros(len(part), np.int64)
        for b in batches_by_length(lens, 48 * 1024, 96):
            enc = tok([part[i] for i in b], add_special_tokens=False, padding=True, return_tensors="pt").to(DEV)
            h = model.model(**enc).last_hidden_state[:, -1]
            pr = torch.softmax(model.lm_head(h).float(), -1)
            P[b] = pr[:, ans].cpu().numpy()
            top[b] = pr.argmax(-1).cpu().numpy()
        pd.DataFrame({"doc_id": tw["doc_id"].to_numpy()[c0:c0 + CHUNK], "p_yes": P[:, 0], "p_no": P[:, 1],
                      "p_unk": P[:, 2], "top_token": top}).to_parquet(dest)
        timed(f"qwen chunk {c0 // CHUNK}", len(part), t0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tasks", default="ft,embed,qwen")
    ap.add_argument("--max-epochs", type=int, default=FT["max_epochs"])
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N windows (test share kept)")
    a = ap.parse_args()
    FT["max_epochs"] = a.max_epochs
    a.out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(a.out / "remote_run.log"), logging.StreamHandler()])
    logging.getLogger("httpx").setLevel(logging.WARNING)
    wins = pd.read_parquet(a.data / "windows.parquet")
    if a.limit:
        wins = wins.sample(n=a.limit, random_state=SEED).sort_values("doc_id")
    pb = pd.read_parquet(a.data / "pb.parquet")
    paths = {"bert": ENCODERS["bert"], "finbert": str(a.data / "models" / "finbert")}
    log.info("windows %d (test %d), gpu %s", len(wins), int(wins["is_test"].sum()), torch.cuda.get_device_name() if DEV == "cuda" else DEV)
    # PhraseBank test sentences as pseudo-windows (doc_id = -(sentence_id + 1)) for the appendix check
    pbt = pb[pb["split"] == "test"]
    pbw = pd.DataFrame({"doc_id": -(pbt.index.to_numpy() + 1), "window_text": pbt["sentence"].to_numpy(),
                        "ticker": "the company", "is_test": True})
    tasks = a.tasks.split(",")
    if "ft" in tasks:
        for n, p in paths.items():
            finetune(n, p, pb, wins, a.out)
    if "embed" in tasks:
        for n, p in paths.items():
            embed(n, p, pbw, a.out, "_pb")
            embed(n, p, wins, a.out)
    if "qwen" in tasks:
        qwen(pbw, a.out, "_pb")
        qwen(wins, a.out)
    log.info("all done")


if __name__ == "__main__":
    main()
