# What Makes Good In-Context Examples for Text Simplification?

This repository contains the implementation of our group project on demonstration selection strategies for In-Context Learning (ICL) in Text Simplification.

We compare two selection paradigms:
*   **Metric-Based Selection**
*   **Clustering-Based Selection**

Experiments are conducted on:
*   **ASSET** (English)
*   **MCTS** (Chinese)

## Project Overview

In-context learning performance is highly sensitive to the choice of demonstrations. This project investigates:

1. How do different in-context example retrieval strategies affect the performance of in-context learning for text simplification? 
2. How does the number of in-context examples influence text simplification performance under in-context learning?



## Repository Structure

```text
simplification_icl/
│
├── data/                      # Shared dataset directory
│   ├── raw/                   # Original dataset files
│   │   ├── asset/
│   │   └── mcts/
│   │
│   └── processed/             # Preprocessed / split data
│       ├── asset/
│       └── mcts/
│
├── Metric-based Selection/    # Metric-based ICL pipeline
│
└── Clustering-based Selection/ # Clustering-based ICL pipeline
```

## Experimental Setup

- Shot budgets: k ∈ {0, 1, 2, 4, 6, 8, 10, 15}
- Models: Llama-3.1-8B-Instruct, Qwen-2.5-7B-Instruct
- Primary evaluation metric: SARI
- Secondary metrics: BLEU

## Reproducibility

- Both selection methods operate on the same candidate pools and evaluation splits to ensure a controlled comparison.
- Fixed random seed = 42.
- Identical inference hyperparameters across methods.
- Chinese evaluation requires Stanford CoreNLP tokenization.