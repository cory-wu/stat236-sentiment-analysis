# Design: the supervision × prior-knowledge grid on one return-label test

This is the design the code implements, written before the run (2026-12-05) and lightly edited for sharing. Section numbers are cited in the code's docstrings. Section 9 records what the build found where it differed from the plan. Results are in `results/` and summarized in the README.

## 1. Purpose

Lewis's Table 1 sorts the sentiment methods in the literature by two axes: the **prior linguistic knowledge** they start from (general language, finance, task data only) and the **task-specific supervision** used to build the scoring rule (none, human labels, returns). The literature can't compare cells, because each study differs in data, period, horizon and model at once (the instructor's "not directly comparable" point).

This experiment fills every cell with a concrete method and scores all of them **on the same articles, against the same return labels, with the same metric**. Everything that is not an axis of the table is held fixed. Differences between cells are then differences in prior knowledge, supervision and, where unavoidable, method, and the spec names which comparisons isolate one factor (Section 7).

Question answered: on the same test, how much does each source of prior knowledge and each source of supervision buy, and how much does the amount of return-labelled data matter?

## 2. The grid

| Prior knowledge | None (score used as is) | Human labels (PhraseBank) | Returns (FNSPID 2017–21) |
|---|---|---|---|
| **General language** | Harvard GI dictionary; prompted Qwen2.5-3B-Instruct | BERT-base fine-tuned on PhraseBank | BERT-base frozen + logistic head on return signs |
| **Finance** | Loughran–McDonald dictionary | FinBERT fine-tuned on PhraseBank | FinBERT frozen + logistic head on return signs |
| **Task data only** | — (empty by construction) | HC dictionary trained on PhraseBank | HC dictionary trained on returns; SESTM |

Eleven methods in eight cells. Model identifiers:
- BERT-base: `bert-base-uncased` (Devlin et al. 2019).
- FinBERT: `yiyanghkust/finbert-pretrain`, Huang, Wang and Yang's pretrain-only model (BERT-base architecture, own finance vocabulary). It has not been fine-tuned on any sentiment labels. That is the reason to use it rather than `ProsusAI/finbert` or `finbert-tone`: we do the fine-tuning ourselves, the same way as for BERT.
- LLM: `Qwen/Qwen2.5-3B-Instruct`.

## 3. Held fixed across every method

### 3.1 Sample, label and split

- **Articles:** FNSPID Nasdaq.com archive, the 482,675 articles left after the existing filters (one stock per article, mis-tagged tickers and market wraps dropped, ETFs dropped, price coverage, near-duplicates merged).
- **Price-event articles removed from every split** (training, validation, test). These are the 48,012 templated articles flagged by `data/price_events.py`, which leak the label. This is now the main sample, not a sensitivity run.
- **Label:** $y_i = \mathbf 1\{r_i > 0\}$, where $r_i$ is the stock's return from the close two trading days before the article's date to the close one day after, minus SPY's return over the same window.
- **Split:** fit on 2017–20, validate on 2021, refit on 2017–21 with the chosen settings, test on 2022–23. Methods with nothing to tune are fit on 2017–21 directly.
- **Test set:** **all** 2022–23 articles left after removing price events (about 192,000). The GPU makes a subsample unnecessary, so every method scores every test article.

### 3.2 The text each method sees: title + first 512 tokens

The encoders can read at most 512 tokens, so every method in the grid reads the same window. Otherwise a gap between word methods and encoders would partly be a gap in how much text they read.

- **Definition:** title, a newline, then the article body cut at the point where `bert-base-uncased`'s tokenizer reaches 512 tokens for title + body, counting [CLS] and [SEP]. This is about 350–400 words.
- **One window, one tokenizer:** the window is built once with BERT's tokenizer and stored as text (`window_text`). Every method gets that same string:
  - the word methods re-tokenize it with the existing word tokenizer;
  - FinBERT tokenizes it with its own vocabulary and truncates at 512 if needed (we log how often, expected rare);
  - Qwen gets it inside its prompt.
- **What has to be rebuilt:** the document–term matrix and vocabulary, from `window_text`. The vocabulary is words in at least 50 training (2017–21) windows, plus every LM and Harvard GI word.
- **Full-text check (appendix only):** HC, SESTM, LM and GI re-run on the full article text. This shows how much the word methods lose by being truncated, which is an advantage they have in practice.

### 3.3 Training data

**Return column.** All four return-trained methods (HC, SESTM, BERT + head, FinBERT + head) train on the same articles:
- all 2017–21 windows after the price-event filter;
- tuning (where any) fits on 2017–20 and validates on 2021;
- final fit on 2017–21.

Embeddings are computed for every article on a RunPod GPU (Section 6), so the encoder heads get the full training set, not a subsample.

**Human-label column.** All three human-label methods (BERT fine-tuned, FinBERT fine-tuned, HC on PhraseBank) train on the same PhraseBank sentences with the same labels:
- **Sentences:** the ≥50%-agreement release (4,846 sentences).
- **Labels:** positive vs negative, with neutral sentences dropped (about 1,967 left). This matches the binary return label and HC's two-class theory. The fine-tunes are two-class, not the usual three-class.
- **Split, stratified by label, seed 236:** 70% train, 10% validation, 20% held-out PhraseBank test.
  - the validation 10% is used only to pick the encoders' number of fine-tuning epochs;
  - HC has nothing to tune and trains on the 70%;
  - the 20% feeds the secondary evaluation (Section 5.3).

**No-supervision column.** No training. LM and GI are used as published, and the LLM prompt is fixed before any test result is seen.

### 3.4 Tuning

- **One validation scheme and one criterion for every method with settings:** fit on 2017–20, pick the setting with the highest **2021 within-day AUC**, refit on 2017–21.
  - **SESTM:** the existing grid (words per side ∈ {25, 50, 100, 250, 500}, κ quantile ∈ {0.86, 0.90, 0.94}, λ ∈ {1, 5, 10}). It now uses `criterion="auc"` computed within day, instead of the paper's L1 rank loss. This differs from an earlier full-text run, which used the rank loss.
  - **Encoder return heads:** L2-penalized logistic regression on standardized embeddings, with C ∈ {1e-4, 1e-3, 1e-2, 1e-1, 1}.
  - **PhraseBank fine-tunes:** epochs ∈ {1, …, 4}, chosen by validation-sentence AUC. These are the only settings not chosen on 2021 returns, because they belong to the human-label column.
- **No tuning:** HC (both versions), LM, GI, the LLM. HC needing no tuning is a property we report, not a handicap to correct.
- **Fixed fine-tuning settings, same for both encoders, not tuned:** learning rate 2e-5, batch size 32, maximum length 128 for PhraseBank sentences, AdamW, linear decay with 10% warm-up, seed 236.

### 3.5 One scoring rule for every word list

An earlier version of the code scored LM as (pos − neg) / article length and HC as (pos − neg) / (pos + neg). Ranking differs between the two rules, so any LM–HC gap was partly a scoring gap. Now every signed word list uses

$$\hat s_i = \frac{\sum_{j \in \mathcal P} X_i(j) - \sum_{j \in \mathcal N} X_i(j)}{\sum_{j \in \mathcal P \cup \mathcal N} X_i(j)}, \qquad \hat s_i = 0 \text{ if no listed word occurs.}$$

This applies to Harvard GI, LM, HC on PhraseBank and HC on returns (sign weights). SESTM keeps its own penalized-likelihood scorer, because the scorer is part of the method (earlier hybrid runs, `methods/hybrid.py`, showed it accounts for most of SESTM's edge over HC).

### 3.6 Every method outputs one real-valued score per article

| Method | Score |
|---|---|
| Dictionaries, HC | $\hat s_i$ above |
| SESTM | $\hat p_i$ from penalized likelihood |
| Encoder + return head | predicted log-odds of $y_i = 1$ |
| Fine-tuned encoder | $P(\text{pos}) - P(\text{neg})$ from the two-class head, equivalently a monotone transform of the logit |
| Qwen | $P(\text{YES}) - P(\text{NO})$, from next-token probabilities renormalized over {YES, UNKNOWN, NO} |

Ties count as half in AUC. Every method's **coverage** (the share of test articles with a nonzero score, or, for continuous scores, the share not tied at the modal value) is reported next to its AUC. On full article text LM's coverage was 86%; it is lower on the window (80%).

## 4. Method details

### 4.1 Dictionaries (None column)

- **LM:** `LM_MasterDictionary_1993-2025.csv`, the Positive and Negative columns, lower-cased.
- **Harvard GI:** Harvard IV-4 "Positiv" and "Negativ" categories (from the General Inquirer spreadsheet `inqtabs`, or the copy bundled with `pysentiment2`; record which one and its sha256 in `raw/MANIFEST.md`).
  - Strip sense markers ("CHARGE#1" → "charge").
  - Drop any word on both lists after stripping, and record the count.

### 4.2 Prompted LLM (None column)

- **Model:** `Qwen/Qwen2.5-3B-Instruct`, bf16, deterministic (no sampling).
- **Prompt:** adapted from Lopez-Lira and Tang (2025). Check the wording against the paper before running and record the final text in the code. The draft:
  - System: "You are a financial expert with stock recommendation experience."
  - User: "Answer "YES" if good news, "NO" if bad news, or "UNKNOWN" if uncertain. Answer with one word. Is this article good or bad for the stock price of the company with ticker {TICKER} in the short term?\n\n{window_text}"
- **Score:** one forward pass on the chat-templated prompt, then the next-token probabilities of the first token of "YES", "NO" and "UNKNOWN" (check that each is a single token in Qwen's tokenizer; otherwise use the first-token probability and log the issue).
  - $\hat s_i = (P_{\text{YES}} - P_{\text{NO}})/(P_{\text{YES}} + P_{\text{NO}} + P_{\text{UNK}})$.
  - Also store the argmax answer, so we can report the three-way version Lopez-Lira and Tang use and its share of ties.
- **No tuning,** no few-shot examples, prompt fixed before any test score is computed.
- **Look-ahead:** Qwen2.5 was released September 2024 and its training data plausibly include 2022–23 news. The paper reports this cell with that caveat (Section 8).

### 4.3 Encoders, fine-tuned on PhraseBank (Human-labels column)

- BERT-base and FinBERT-pretrain, each with a fresh two-class linear head on [CLS].
- Full fine-tuning on the PhraseBank 70% split with the fixed settings in 3.4; epochs chosen on the 10% split.
- Then scoring of every test window (maximum length 512) and the 20% PhraseBank test sentences.
- Sanity gate: held-out PhraseBank AUC (positive vs negative) ≥ 0.90 for both. Published three-class accuracies are about 85–88%, and two-class positive vs negative is easier. If either fails, debug before scoring articles.

### 4.4 Encoders, frozen, with a return-trained head (Returns column)

- **Embedding:** BERT-base and FinBERT-pretrain, frozen, fp16, maximum length 512. The embedding is the **mean of the last hidden layer over non-padding tokens** (768 dimensions).
  - One choice for both encoders, fixed in advance. [CLS] is not used because a pretrain-only [CLS] vector is not trained to summarize the input.
  - Embed every train, validation and test window (about 434,000 articles × 2 encoders).
- **Head:** `sklearn` logistic regression, L2 penalty, on embeddings standardized with training means and standard deviations. C is tuned as in 3.4.

### 4.5 HC dictionaries (Task-data-only row)

- **HC on returns:** existing method, re-run on the window document–term matrix.
  - Binomial z per word against the base rate, with the day-level sign-flip variance (`screen.cluster_calibrated_z`).
  - Words seen in fewer than 20 training windows are not tested.
  - HC+ with α₀ = 0.10, sign weights, scored by the rule in 3.5.
- **HC on PhraseBank:** the same method on the PhraseBank 70% split (positive vs negative). There are no days, so plain binomial z is used without the day-level calibration.
  - The minimum count is lowered to 5 sentences, because 20 would leave almost nothing to test in about 1,400 sentences.
  - This minimum count is the one setting that differs between the two HC versions, and it is fixed here, not tuned.
  - The learned list is applied to the article windows with the rule in 3.5.

### 4.6 SESTM (Returns, task data only)

Existing implementation (2021 working-paper version: screen, topic estimation by regression on return ranks, penalized-likelihood scoring), re-run on the window document–term matrix, tuned by 2021 within-day AUC (3.4).

**Note on supervision:** SESTM's topic step uses the *rank* of $r_i$, not just its sign, so it sees slightly more of the label than the other return-trained methods. We keep it as published and say so. We also run a **sign-only SESTM**, which replaces the return rank with $y_i$ in the topic step, and report it in a footnote so the reader can see whether the extra information matters.

## 5. Evaluation

### 5.1 Main metric

- **Within-day AUC** of each method's score for $y_i$ on the full 2022–23 test set, meaning AUC computed only over pairs of articles from the same day and pooled across days.
  - Market adjustment removes the shared daily move, but not other shocks common to a day; the within-day AUC is unaffected by those and matches what a daily ranking uses.
- **95% intervals** from a day-block bootstrap, 1,000 resamples, seed 236.
- **Also reported:** pooled AUC and coverage.

### 5.2 Comparisons named in advance

Paired differences in within-day AUC, with day-block bootstrap intervals and p-values computed on the same resamples, and a Holm correction across this list:

| # | Contrast | What varies | Held fixed |
|---|---|---|---|
| S1 | BERT returns vs BERT PhraseBank | supervision | encoder |
| S2 | FinBERT returns vs FinBERT PhraseBank | supervision | encoder |
| S3 | HC returns vs HC PhraseBank | supervision | method (except minimum count) |
| P1 | FinBERT vs BERT, PhraseBank-tuned | finance pretraining | architecture, supervision |
| P2 | FinBERT vs BERT, return head | finance pretraining | architecture, supervision |
| P3 | LM vs Harvard GI | finance vs general list | scoring rule, no supervision |
| M1 | SESTM vs HC on returns | method (cutoff + scorer) | supervision, prior |

Every other pair (for example Qwen vs SESTM) differs in method, prior and supervision at once. The paper may report these differences but does not attribute them to either axis.

### 5.3 Secondary evaluations (appendix)

1. **PhraseBank held-out test (20% split):** AUC positive vs negative for all eleven methods. This is the human-label counterpart of the main test: "do prices agree with people?" read from both sides.
2. **Learning curve:** the four return-trained methods refit on nested random subsets of the 2017–21 training articles, of size 10,000, 50,000 and all (about 242,000), seed 236. The settings tuned at full size are reused, and the test is the main one.
   - This answers the proposal's "how much labeled data matters" for each method.
   - It is cheap once the embeddings exist.
3. **Full-text word methods** (3.2).
4. **Sign-only SESTM** (4.6).

### 5.4 Dropped from the paper's main text

- the 2×2 SESTM/HC hybrids;
- the simulation study;
- long–short portfolios and Fama–French alphas;
- event-time curves.

They came from an earlier three-method design on full article text and are not part of this repository. **The leak finding stays in the main text**, because it is why price-event articles are removed.

## 6. Compute plan

**Mac (M2 Pro) jobs:**
- the window build;
- the new document–term matrix;
- HC, SESTM, LM, GI;
- logistic heads on stored embeddings;
- all evaluation.

**RunPod jobs, one pod:**
1. PhraseBank fine-tunes, BERT and FinBERT (minutes).
2. Score every test window and the PhraseBank test split with both fine-tuned models.
3. Frozen mean-pooled embeddings of every window for both encoders: about 870,000 forward passes at 512 tokens.
4. Qwen2.5-3B scores for every test window: about 192,000 prefill-only passes of about 600 tokens.

**Pod setup:**
- GPU: one A100 80GB, or an L40S if no A100 is free.
- Expected wall time 1.5–2.5 hours, expected cost $3–6.
- Spending cap: `gpu/pod_orchestrate.py watch --cap-usd`. The watcher pulls partial output and terminates the pod at the cap.
- Orchestration: `gpu/pod_orchestrate.py` (up / status / pull / watch / down): files move by tar over ssh, and the pod is **terminated when its jobs finish**.
- Inputs: `window_text` parquet (`doc_id`, `window_text`, `ticker`) and the PhraseBank splits.
- Outputs: `.npy` embeddings in fp16 (about 1.3 GB per encoder) and `.parquet` scores keyed by `doc_id`.

**Smoke test first:** the whole pod script on 1,000 windows, checking shapes, timing and cost per 1,000, before the full run.

## 7. Code and outputs

The plan's module list changed during the build. The README's "Layout" and "Reproduce" sections describe the code as built and the files each step writes.

## 8. What is not equalized, stated in the paper

- **Architecture and capacity** differ between cells. The paper attributes gaps to a factor only for the contrasts in 5.2.
- **Look-ahead bias,** by method:

  | Method | Training or source text ends | Overlaps the 2022–23 test? |
  |---|---|---|
  | Harvard GI | 1960s | no |
  | BERT | 2018 | no |
  | FinBERT-pretrain | 2019 or earlier (verify in Huang et al.) | probably no |
  | LM master dictionary | 1993–**2025** version | yes, slight: the lists are updated with later filings. Check whether the 2022–23 additions matter, or use an older release if one is at hand |
  | Qwen2.5 | data through about 2024 | likely yes |
  | HC, SESTM, heads | 2021 | no |

- **Domain shift in the human-label column:** PhraseBank is single sentences about Finnish firms, scored here on US article windows. The shift is the same for every method in that column, so it moves the column, not comparisons within it.
- **SESTM sees return ranks** (4.6).

## 9. Build notes

- **Windows:** 482,675 built (mean 454 BERT tokens; 69.8% reach the 512 limit; no character-cap cuts). Window DTM: 22,399 words. Main sample without price events: 434,663 windows (241,507 for training 2017–21, 193,156 for testing).
- **Harvard GI:** the `HIV-4.csv` copy bundled in `pysentiment2` 0.1.1 (the inquirer site did not answer). sha256 `32e87330…bdc6417db`, saved to `raw/gi/`. That gives 1,622 positive and 1,992 negative words; 15 words were on both lists and are dropped.
- **FinBERT:** `yiyanghkust/finbert-pretrain` (revision 88ab954a), re-saved as safetensors with its pooler (`BertForPreTraining`), tokenizer lower-cased. **11% of windows exceed 512 FinBERT tokens** (smoke test: 112 of 1,000) and are truncated, because its vocabulary splits finance text differently from BERT's. This is a deviation from "expected rare" in 3.2; the paper should mention it.
- **Qwen prompt:** checked against Lopez-Lira and Tang (Section 4, ar5iv version of 2024-09-11) and used verbatim, except that "headline" becomes "article" and the ticker replaces the company name. Qwen's default system message is kept. YES, NO and UNKNOWN are each a single token. Smoke test: 99% of probability mass on the three answers; argmax shares NO 76%, YES 13%, UNKNOWN 11% (gate passed).
- **Fine-tune gates:** BERT best epoch 4, PhraseBank test AUC 0.984; FinBERT validation AUC 0.99 (gate passed).
- **SESTM tuned (within-day AUC on 2021):** 100 words per side, κ quantile 0.90, λ = 10. Sign-only version: same words, λ = 5.
- **Pod:** A100 80GB PCIe at $2.09/h. Pod throughput: about 750–800 windows/s for the encoders and about 41 windows/s for Qwen.
