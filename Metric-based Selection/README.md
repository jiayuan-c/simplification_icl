# Metric-based In-Context Learning

This repository contains the experimental implementation for  
**Metric-Based In-Context Learning (ICL)** applied to **Text Simplification (TS)**.

We investigate whether automatic TS evaluation metrics can be used as a principled signal to select high-quality in-context demonstrations for large language models.

---

## 1. Project Overview

In-context learning performance is highly sensitive to demonstration selection.  
This project explores:

- Metric-based demonstration selection
- Random selection baselines
- Multi-shot scaling (0, 1, 2, 4, 6, 8, 10, 15 shots)
- Evaluation on:
  - ASSET (English TS)
  - MCTS (Chinese TS)

Demonstration Selection Metrics:
- SARI
- Compression Ratio (CR)

LLM Evaluation Metrics:
- SARI
- BLEU

---

## 2. Directory Structure

```text
Metric-based Selection/
├── scripts/
│
│   ├── score_multiref_pool_sari_cr_corenlp.py   # Step 1: Score candidate pool (SARI / CR)
│
│   ├── select_demos_topk.py                     # Step 2: Metric-based top-k selection
│   ├── select_demos_random.py                   # Step 2: Random selection baseline
│
│   ├── run_metric_icl_togetherai.py             # Step 3: Metric-based ICL (TogetherAI)
│   ├── run_random_selection_togetherai.py       # Step 3: Random baseline
│   ├── run_zeroshot_ts_togetherai.py            # Step 3: Zero-shot baseline
│
│   ├── make_easse_report.py                     # Step 4: Generate EASSE report
│
│   └── corenlp_tokenizer.py                     # Chinese tokenizer
│
└── src/
    └── datasets/
        ├── asset.py                             # Loads the English ASSET multi-reference dataset
        └── mcts.py                              # Loads the Chinese MCTS multi-reference dataset
```

## 3. Pipeline Overview

The full metric-based ICL pipeline consists of 4 stages:

### Step 1 — Score Candidate Pool

For multi-reference datasets (ASSET / MCTS):

```bash
python scripts/score_multiref_pool_sari_cr_corenlp.py --dataset asset --split train --prefer_easse
```
Outputs:

Candidate pool with SARI and Compression Ratio (CR)

### Step 2 — Select Top-k Demonstrations

#### Metric-based:

a. SARI-based:
```bash
python scripts/select_demos_topk.py --pool_path data/processed/asset/pools/asset_train_pool_scored_sari_cr.jsonl --out_dir data/processed/asset/demos --metric_key score.sari_loo --ks 1 2 4 6 8 10 15

```

b. CR-based:
```bash
python scripts/select_demos_topk.py --pool_path data/processed/asset/pools/asset_train_pool_scored_sari_cr.jsonl --out_dir data/processed/asset/demos --metric_key score.cr --ks 1 2 4 6 8 10 15
```

#### Random baseline:

```bash
python scripts/select_demos_random.py --pool_path data/processed/asset/pools/asset_train_pool_scored_sari_cr.jsonl --out_dir data/processed/asset/demos_random --out_prefix asset_train_random_seed42 --ks 1 2 4 6 8 10 15 --seed 42
```

### Step 3 — Run ICL Generation

#### Metric-based ICL (TogetherAI):

```bash
python scripts/run_metric_icl_togetherai.py --model "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo" --metric_name SARI --demo_dir data/processed/asset/demos --demo_template "asset_train_topk_sari_loo_k{k:03d}.jsonl" --ks 1 2 4 6 8 10 15 --input_path data/processed/asset/asset.test.orig --out_dir results/asset/sys --out_prefix llama31_sari_topk_raw --temperature 0 --max_tokens 256 --no_clean --progress_every 1 --resume
```

### Zero-shot:
```bash
python scripts/run_zeroshot_ts_togetherai.py --models "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo" --input_path data/processed/asset/asset.test.orig --out_dir results/asset/sys --out_prefix zeroshot --temperature 0 --max_tokens 256 --progress_every 1 --resume
```

### Step 4 — Evaluation (EASSE)
```bash
python -X utf8 scripts\make_easse_report.py --orig "data/processed/asset/asset.test.orig" --refs "data/processed/asset/asset.test.simp.0,data/processed/asset/asset.test.simp.1,data/processed/asset/asset.test.simp.2,data/processed/asset/asset.test.simp.3,data/processed/asset/asset.test.simp.4,data/processed/asset/asset.test.simp.5,data/processed/asset/asset.test.simp.6,data/processed/asset/asset.test.simp.7,data/processed/asset/asset.test.simp.8,data/processed/asset/asset.test.simp.9" --sys "results/asset/sys/llama31_sari_topk_raw_k001.txt" --out "results/asset/reports/llama31_sari_k001.html" --metrics "sari,bleu"
```

Metrics used:
SARI (primary) and BLEU (secondary analysis)

## 4. Chinese Tokenization (MCTS Only)
For MCTS, evaluation requires tokenized input.

Start Stanford CoreNLP server: 
```bash
java -mx4g -cp "stanford-corenlp-4.5.10.jar;stanford-corenlp-4.5.10-models-chinese.jar" edu.stanford.nlp.pipeline.StanfordCoreNLPServer -port 9000
```
Then run scoring with:
```bash
--tokenizer corenlp
```

## Notes

a. Data is stored outside this folder.

b. results/ and figures/ are git-ignored.

c. Stanford CoreNLP must be downloaded manually from the official website before use:
https://stanfordnlp.github.io/CoreNLP/

d. For strict reproducibility, use fixed seed = 42.