# Comparing financial sentiment methods on one return-label test

Code for the empirical comparison in our STAT 236 final project. The literature sorts sentiment methods by two choices:

- **prior knowledge:** general language, finance, or task data only;
- **supervision:** none, human labels (Financial PhraseBank), or stock returns.

Published studies differ in data, period and return horizon all at once, so they can't be compared with each other. This code puts one method in each cell of that grid and scores every method on the same articles, against the same label, with the same metric.

The design is in [DESIGN.md](DESIGN.md), and the results are in [`results/`](results/).

## Setup in brief

- **Articles:** FNSPID's Nasdaq.com news archive, one stock per article, after cleaning (482,675 articles, 2017–23).
  - The 48,012 templated price-event articles ("X shares rose 5% today") are removed, because their text states the label.
  - That leaves 241,507 training articles (2017–21) and 193,156 test articles (2022–23).
- **Label:** whether the stock's return beat SPY, measured from the close two trading days before the article to the close one day after.
- **Text:** every method reads the same window, the title plus the article body up to 512 `bert-base-uncased` tokens.
- **Tuning:** methods with settings fit on 2017–20, pick settings by within-day AUC on 2021, then refit on 2017–21.
- **Metric:** within-day AUC. Of two articles published on the same day, it is the probability that the one whose stock went up gets the higher score.
  - The 95% intervals resample whole days (1,000 draws).
  - Seven pre-specified paired comparisons use a Holm correction.

## Methods

| Prior knowledge | None | Human labels (PhraseBank) | Returns |
|---|---|---|---|
| General | Harvard GI dictionary | BERT-base, fine-tuned | BERT-base frozen + logistic head |
| Finance | Loughran–McDonald dictionary | FinBERT-pretrain, fine-tuned | FinBERT-pretrain frozen + logistic head |
| Task data only | — | HC dictionary | HC dictionary; SESTM |

- **Word lists** (GI, LM, both HC dictionaries) all use one scoring rule: (pos − neg) / (pos + neg).
- **HC dictionary:**
  1. Test each word with a z-statistic computed within days. Its variance comes from day-level sign flips, which accounts for news shared by articles on the same day.
  2. Set the cutoff with Higher Criticism (Donoho and Jin).
  3. Weight each kept word by its sign.
- **SESTM** follows Ke, Kelly and Xiu: screen words, estimate positive and negative topics, then score articles by penalized likelihood.
- **No LLM cell.** An earlier version also prompted Qwen2.5-3B-Instruct. It was dropped, because the model was released in 2024 and its training text probably overlaps the 2022–23 test period.

## Results (within-day AUC, 2022–23 test set)

| Method | AUC | 95% interval |
|---|---|---|
| SESTM | 0.534 | [0.530, 0.538] |
| FinBERT, PhraseBank | 0.531 | [0.527, 0.536] |
| FinBERT, returns | 0.529 | [0.525, 0.533] |
| BERT, returns | 0.526 | [0.522, 0.531] |
| Loughran–McDonald | 0.516 | [0.513, 0.520] |
| HC, returns | 0.516 | [0.512, 0.521] |
| BERT, PhraseBank | 0.514 | [0.510, 0.518] |
| Harvard GI | 0.508 | [0.504, 0.511] |
| HC, PhraseBank | 0.506 | [0.503, 0.509] |

Other result files:
- `results/contrasts.csv`: the seven paired comparisons;
- `results/phrasebank_test.csv`: AUC on 394 held-out PhraseBank sentences;
- `results/learning_curve.csv`: training on 10,000, 50,000 and all return-labelled articles;
- `results/tuning_*.csv`: tuning grids;
- `results/info_words.json`: word-list sizes;
- `results/grid_table.tex`: the grid as a LaTeX table.

## Data (not included)

The data are not redistributed here. Put them under `~/data/stat236/raw/`, or point the `STAT236_DATA` environment variable at another root.

| Path under `raw/` | Source | License |
|---|---|---|
| `fnspid/nasdaq_exteral_data.csv` (23 GB) | [FNSPID](https://huggingface.co/datasets/Zihan1004/FNSPID), `Stock_news/` | CC BY-NC 4.0 |
| `prices/full_history/*.csv` | FNSPID, `Stock_price/full_history.zip` (unzipped) | CC BY-NC 4.0 |
| `lm/LM_MasterDictionary_1993-2025.csv` | [Loughran–McDonald, Notre Dame SRAF](https://sraf.nd.edu/loughranmcdonald-master-dictionary/) | academic use |
| `gi/HIV-4.csv` | Harvard IV-4, the copy bundled in the `pysentiment2` 0.1.1 package; sha256 `32e87330fe6fd10ed1980d73baa1f50d89e6a0ca32137e4327beb41bdc6417db` | General Inquirer terms |
| `phrasebank/` (unzipped `FinancialPhraseBank-v1.0.zip`) | [Financial PhraseBank](https://huggingface.co/datasets/takala/financial_phrasebank) (Malo et al. 2014) | CC BY-NC-SA 3.0 |

No other data are needed.

## Reproduce

```bash
pip install -r requirements.txt
python3 -m pytest -q                                  # 60 tests on synthetic data, ~15 s

# 1. Data: clean articles, labels, price index (~14 min, 3.6 GB peak memory on an M2 Pro)
python3 hc_sentiment/run_data.py
# 2. Text windows (title + 512 BERT tokens) and the window document-term matrix (~7 min)
python3 hc_sentiment/run_window.py
python3 hc_sentiment/run_window.py --dtm
# 3. Inputs for the GPU job: PhraseBank split, windows without price events, FinBERT as safetensors
python3 hc_sentiment/prepare_gpu_inputs.py --finbert
# 4. Word methods: GI, LM, HC (returns and PhraseBank), SESTM and its sign-only variant (~2 min)
python3 hc_sentiment/run_grid.py words
# 5. GPU job: PhraseBank fine-tunes and frozen embeddings (about 35 min on one A100 80GB)
python3 hc_sentiment/gpu/pod_job.py --data ~/data/stat236/pod/data --out ~/data/stat236/pod/out
# 6. Return heads, evaluation, every table (~6 min)
python3 hc_sentiment/run_grid.py evaluate
```

Notes on the steps:
- **Step 5 on RunPod:** `gpu/pod_orchestrate.py` (`up`, `run`, `watch`, `down`) runs step 5 there instead of on a local GPU. It needs the `runpod` package, an API key in `~/.runpod/config.toml` and an SSH key. The pod installs its dependencies with `gpu/pod_setup.sh`. The rerun took 35 minutes on one A100 80GB (about $1.20).
- **Quick GPU test:** `pod_job.py --limit 1000` runs every GPU task on 1,000 windows.
- **Outputs:** results are written to `~/data/stat236/results/grid/`. The copies in `results/` were taken from there.
- **Reproducibility:** everything uses seed 236. The FinBERT checkpoint is `yiyanghkust/finbert-pretrain` at revision `88ab954a`. The other encoder is `bert-base-uncased`.
- **Rerun check (2026-12-05):** the whole pipeline was rerun from this repository into a fresh data folder, with the GPU step on a new RunPod A100 (35 min, about $1.20). Every intermediate file and every reported number matched the original run exactly: the windows, vocabulary and document-term matrix, every method's score for every test article, all AUCs and intervals, the seven comparisons, the PhraseBank check, the learning curve and the tuning tables. The files in `results/` come from that rerun.

## Layout

| Path | What it does |
|---|---|
| `hc_sentiment/config.py` | Paths, split years, seed |
| `hc_sentiment/data/` | Reads the CSV and applies the filters: one stock per article, mis-tagged tickers and market summaries, ETFs, price coverage, near-duplicates. Computes labels, flags price-event articles, builds the windows, the PhraseBank split and the document-term matrix |
| `hc_sentiment/methods/screen.py` | Per-word statistics and the day-level sign-flip calibration |
| `hc_sentiment/methods/hc.py` | HC+ threshold and the HC dictionary |
| `hc_sentiment/methods/sestm.py` | SESTM: screening, topics, penalized-likelihood scoring, tuning |
| `hc_sentiment/methods/dictionaries.py`, `lm.py` | GI and LM lists, the shared word-list scorer |
| `hc_sentiment/methods/hybrid.py`, `simulate.py` | SESTM/HC hybrids and a synthetic-data generator, used by the tests |
| `hc_sentiment/evaluation/metrics.py` | AUC, within-day AUC, day-block bootstrap, paired tests |
| `hc_sentiment/evaluation/phrasebank.py` | PhraseBank loader |
| `hc_sentiment/gpu/` | The GPU job and the RunPod helper |
| `hc_sentiment/run_*.py`, `prepare_gpu_inputs.py` | The pipeline steps above |

## Caveats

- **Look-ahead.** The LM dictionary release used here runs to 2025. Every return-trained method uses data only through 2021, and BERT's pretraining ends in 2018.
- **FinBERT truncation.** FinBERT's own tokenizer splits finance text more finely, so it truncates 13% of windows at its 512-token limit.
- **Domain shift.** PhraseBank consists of single sentences about Finnish firms, while the test articles are US news.
- **The label window** opens two days before publication. AUC measures agreement with the price move around publication, not prediction of later returns.
