# 🏗️ FraudSpotter — Architecture Document

> **Project:** FraudSpotter — Fake/Deepfake News Headline Detector  
> **Course:** CSE472 — Deep Learning for Natural Language Processing  
> **Last Updated:** October 2026

---

## Table of Contents

1. [System Overview](#1-system-overview)
2. [High-Level Architecture](#2-high-level-architecture)
3. [Directory Layout](#3-directory-layout)
4. [Data Pipeline](#4-data-pipeline)
5. [Model Architecture](#5-model-architecture)
6. [Training Pipeline](#6-training-pipeline)
7. [Evaluation Pipeline](#7-evaluation-pipeline)
8. [Explainability Layer (SHAP)](#8-explainability-layer-shap)
9. [Interactive Demo (Gradio)](#9-interactive-demo-gradio)
10. [Configuration Management](#10-configuration-management)
11. [Orchestration — `run_pipeline.py`](#11-orchestration--run_pipelinepy)
12. [Dependency Stack](#12-dependency-stack)
13. [Data Flow Diagram](#13-data-flow-diagram)
14. [Component Interaction Diagram](#14-component-interaction-diagram)

---

## 1. System Overview

FraudSpotter is an end-to-end NLP pipeline that fine-tunes pretrained transformer models (**BERT** and **DistilBERT**) for binary classification of news headlines as **Real** or **Fake**. The system provides:

- **Data ingestion** from two distinct sources (Kaggle + LIAR)
- **Preprocessing** with text normalization and stratified splitting
- **Training** via HuggingFace `Trainer` with class-weighted loss and early stopping
- **Evaluation** with confusion matrices, ROC-AUC curves, and cross-model comparison tables
- **Explainability** using SHAP token-level importance analysis
- **Interactive demo** via a polished, multi-tab Gradio web interface

---

## 2. High-Level Architecture

```mermaid
graph TB
    subgraph Data Layer
        K[Kaggle Dataset<br>~44K articles]
        L[LIAR Dataset<br>~12.8K statements]
    end

    subgraph Preprocessing
        DL[download_kaggle.py]
        DP[data_preprocessing.py]
    end

    subgraph Model Layer
        BERT[BERT-base-uncased<br>~110M params]
        DBERT[DistilBERT-base-uncased<br>~66M params]
    end

    subgraph Training
        TR[train.py<br>WeightedLossTrainer]
    end

    subgraph Evaluation
        EV[evaluate.py<br>Metrics + Plots]
    end

    subgraph Explainability
        SH[explain.py<br>SHAP Explainer]
    end

    subgraph Serving
        GR[demo.py<br>Gradio 3-Tab UI]
    end

    K --> DL --> DP
    L --> DP
    DP --> |train/val/test CSVs| TR
    TR --> |best_model checkpoints| BERT
    TR --> |best_model checkpoints| DBERT
    BERT --> EV
    DBERT --> EV
    BERT --> SH
    DBERT --> SH
    BERT --> GR
    DBERT --> GR
    SH --> GR
    EV --> |figures + reports| OUTPUT[outputs/]
    SH --> |SHAP plots| OUTPUT
```

---

## 3. Directory Layout

```
CSE472/
├── config.yaml                  ← Central configuration (single source of truth)
├── requirements.txt             ← Pinned Python dependencies
├── run_pipeline.py              ← One-shot end-to-end orchestrator
├── .env                         ← Kaggle API credentials (not committed)
│
├── data/
│   ├── download_kaggle.py       ← Kaggle API download + extraction
│   ├── raw/                     ← Raw data (Kaggle CSVs, LIAR TSVs)
│   │   ├── kaggle/              ← True.csv, Fake.csv
│   │   └── liar/                ← train.tsv, valid.tsv, test.tsv
│   └── processed/               ← Cleaned, split CSVs
│       ├── kaggle/              ← train.csv, val.csv, test.csv
│       └── liar/                ← train.csv, val.csv, test.csv
│
├── src/
│   ├── __init__.py              ← Package marker
│   ├── data_preprocessing.py    ← Text cleaning, loading, splitting
│   ├── train.py                 ← HuggingFace Trainer fine-tuning
│   ├── evaluate.py              ← Inference, metrics, plots, comparison
│   ├── explain.py               ← SHAP token-level explainability
│   └── utils.py                 ← Shared helpers (config, device, formatting)
│
├── app/
│   └── demo.py                  ← Gradio interactive demo (3 tabs)
│
├── notebooks/
│   └── analysis.py              ← EDA + evaluation + SHAP (jupytext %)
│
├── models/                      ← Saved checkpoints (not committed)
│   ├── bert/{kaggle,liar}/best_model/
│   └── distilbert/{kaggle,liar}/best_model/
│
└── outputs/
    ├── figures/                 ← Confusion matrices, ROC curves, SHAP plots
    ├── results/                 ← Per-model YAML metric files
    └── reports/                 ← model_comparison.csv
```

---

## 4. Data Pipeline

### 4.1 Data Sources

| Dataset | Source | Size | Domain | Raw Format |
|---|---|---|---|---|
| **Kaggle Fake News** | [Kaggle](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset) | ~44K articles | News articles | CSV (`True.csv`, `Fake.csv`) |
| **LIAR** | [UCSB](https://www.cs.ucsb.edu/~william/data/liar_dataset.zip) | ~12.8K statements | Political statements | TSV (train/valid/test splits) |

### 4.2 Download Flow

```mermaid
graph LR
    A[Kaggle API] -->|download_kaggle.py| B[data/raw/kaggle/]
    C[UCSB ZIP URL] -->|data_preprocessing.py| D[data/raw/liar/]
```

- **Kaggle:** Uses the `kaggle` Python package; credentials via `~/.kaggle/kaggle.json` or `KAGGLE_USERNAME`/`KAGGLE_KEY` env vars (loaded from `.env` via `python-dotenv`).
- **LIAR:** Downloaded directly from UCSB via `urllib`, auto-extracted from ZIP.

### 4.3 Preprocessing — `data_preprocessing.py`

```mermaid
graph TD
    RAW[Raw Data] --> LOAD[Load CSVs / TSVs]
    LOAD --> LABEL[Label Mapping]
    LABEL --> CLEAN[Text Cleaning]
    CLEAN --> FILTER[Drop short texts < 10 chars]
    FILTER --> SPLIT[Stratified Split<br>70% / 15% / 15%]
    SPLIT --> SAVE[Save to data/processed/]
```

**Text cleaning pipeline (`clean_text`):**

1. Lowercase all text
2. Remove URLs (`http...`, `www...`)
3. Strip HTML tags
4. Remove special characters (keep `a-z`, `0-9`, spaces, apostrophes, hyphens)
5. Collapse whitespace

**Label mapping:**
- **Kaggle:** `True.csv` → label `1` (Real), `Fake.csv` → label `0` (Fake)
- **LIAR:** 6-way labels binarised:
  - Real (`1`): `true`, `mostly-true`, `half-true`
  - Fake (`0`): `barely-true`, `false`, `pants-fire`

**Input construction:**
- **Kaggle:** `title + first 200 chars of body`
- **LIAR:** `statement` column only

**Splitting:** Stratified `train_test_split` (scikit-learn) preserving class ratios.

---

## 5. Model Architecture

### 5.1 Model Variants

| Property | BERT (`bert-base-uncased`) | DistilBERT (`distilbert-base-uncased`) |
|---|---|---|
| **Parameters** | ~110M | ~66M |
| **Transformer Layers** | 12 | 6 |
| **Hidden Size** | 768 | 768 |
| **Attention Heads** | 12 | 12 |
| **Tokenizer** | WordPiece | WordPiece |
| **Max Sequence Length** | 128 (configurable) | 128 (configurable) |
| **Relative Speed** | 1× (baseline) | ~2× faster |

### 5.2 Classification Head

Both models use `AutoModelForSequenceClassification` from HuggingFace, which adds a linear classification head on top of the `[CLS]` token embedding:

```
Input Text
    │
    ▼
┌──────────────────────────┐
│  WordPiece Tokenizer     │  ← Subword tokenization, max_length=128
│  (truncation, no padding)│
└──────────────────────────┘
    │
    ▼
┌──────────────────────────┐
│  Transformer Encoder     │  ← 6 layers (DistilBERT) or 12 layers (BERT)
│  (pretrained weights)    │
└──────────────────────────┘
    │
    ▼  [CLS] hidden state (768-dim)
┌──────────────────────────┐
│  Linear(768 → 2)        │  ← Sequence classification head
│  + Softmax               │
└──────────────────────────┘
    │
    ▼
  P(FAKE), P(REAL)
```

**Label mapping in model:**
```python
id2label = {0: "FAKE", 1: "REAL"}
label2id = {"FAKE": 0, "REAL": 1}
```

---

## 6. Training Pipeline

### 6.1 Architecture — `train.py`

```mermaid
graph TD
    CSV[Processed CSVs] --> TOK[Tokenize with<br>AutoTokenizer]
    TOK --> DS[HuggingFace DatasetDict<br>train / val / test]
    DS --> CW[Compute Class Weights<br>sklearn balanced]
    CW --> WLT[WeightedLossTrainer<br>extends HF Trainer]
    WLT --> TRAIN[Training Loop<br>4 epochs + early stopping]
    TRAIN --> EVAL[Evaluate on Test Set]
    EVAL --> SAVE[Save best_model + tokenizer]
    EVAL --> YAML[Save metrics YAML]
```

### 6.2 `WeightedLossTrainer`

A custom `Trainer` subclass that overrides `compute_loss()` to apply class-balanced cross-entropy:

```python
class WeightedLossTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        loss_fn = nn.CrossEntropyLoss(weight=self.class_weights.to(logits.device))
        loss = loss_fn(outputs.logits, labels)
        return (loss, outputs) if return_outputs else loss
```

Class weights are computed using `sklearn.utils.class_weight.compute_class_weight("balanced", ...)` to handle any label imbalance.

### 6.3 Training Configuration

| Hyperparameter | Value | Notes |
|---|---|---|
| Epochs | 4 | With early stopping (patience = 2) |
| Learning Rate | 2e-5 | Standard for BERT fine-tuning |
| Optimizer | AdamW | weight_decay = 0.01 |
| Warmup | 10% of total steps | Linear warmup schedule |
| Batch Size | 16 | Per device |
| Gradient Accumulation | 2 steps | Effective batch size = 32 |
| Mixed Precision | fp16 | Auto-disabled on CPU |
| Eval Strategy | Per epoch | Saves best model by F1 |
| Padding | Dynamic | Via `DataCollatorWithPadding` |

### 6.4 Tokenization Strategy

- **Mode:** Lazy tokenization with `Dataset.map()` (batched)
- **Padding:** Dynamic at batch time via `DataCollatorWithPadding` (avoids wasted computation on short sequences)
- **Truncation:** Hard truncation at `max_length=128` tokens
- **Columns:** Only `input_ids`, `attention_mask`, and `labels` are kept

---

## 7. Evaluation Pipeline

### 7.1 Architecture — `evaluate.py`

```mermaid
graph TD
    CKPT[Saved Checkpoint<br>best_model/] --> LOAD[Load Model + Tokenizer]
    TEST[test.csv] --> INF[Batch Inference<br>batch_size=32]
    LOAD --> INF
    INF --> PREDS[Predictions + Probabilities]
    PREDS --> CM[Confusion Matrix Plot]
    PREDS --> ROC[ROC-AUC Curve]
    PREDS --> CR[Classification Report]
    CR --> CMP[Comparison Table<br>model_comparison.csv]
```

### 7.2 Metrics Computed

| Metric | Scope | Description |
|---|---|---|
| **Accuracy** | Overall | Fraction of correct predictions |
| **Precision** | Per-class + macro | True positives / predicted positives |
| **Recall** | Per-class + macro | True positives / actual positives |
| **F1 Score** | Per-class + macro | Harmonic mean of precision & recall |
| **ROC-AUC** | Binary | Area under the ROC curve |

### 7.3 Inference Path

The `predict()` function in `evaluate.py` performs manual batched inference:
1. Load model and tokenizer from checkpoint
2. Tokenize texts in chunks of `batch_size=32`
3. Run forward pass with `torch.no_grad()` (no gradient computation)
4. Apply `softmax` to get class probabilities
5. Threshold at 0.5 for predictions

### 7.4 Comparison Mode

`evaluate.py --compare` iterates over all 4 model-dataset combinations (BERT × Kaggle, BERT × LIAR, DistilBERT × Kaggle, DistilBERT × LIAR), runs full evaluation for each, and exports a unified `model_comparison.csv`.

---

## 8. Explainability Layer (SHAP)

### 8.1 Architecture — `explain.py`

```mermaid
graph TD
    MODEL[Fine-tuned Model<br>via HF Pipeline] --> WRAP[FraudSpotterExplainer]
    WRAP --> MASKER[shap.maskers.Text<br>regex: non-word split]
    WRAP --> EXPLAINER[shap.Explainer<br>partition-based]
    TEXT[Input Text] --> EXPLAINER
    EXPLAINER --> SV[SHAP Values<br>per token per class]
    SV --> BAR[Bar Chart<br>Top-20 tokens]
    SV --> SUMMARY[Summary Plot<br>Mean SHAP across samples]
```

### 8.2 `FraudSpotterExplainer` Class

| Method | Purpose |
|---|---|
| `__init__(model_dir)` | Loads HF pipeline, initializes SHAP `Explainer` with `Text` masker |
| `_predict_fn(texts)` | Adapter returning `(N, 2)` probability array for SHAP |
| `explain(text)` | Returns `shap.Explanation` for a single text |
| `explain_batch(texts)` | Returns `shap.Explanation` for a batch |
| `plot_text_importance(text)` | Horizontal bar chart of top-20 tokens (sorted by `|SHAP|`) |
| `summary_plot(texts, n)` | Aggregated mean `|SHAP|` across `n` samples |

### 8.3 SHAP Value Interpretation

- **Positive SHAP** → pushes prediction toward **REAL**
- **Negative SHAP** → pushes prediction toward **FAKE**
- Token-level granularity via word-boundary masking (`\W+` regex)

---

## 9. Interactive Demo (Gradio)

### 9.1 Architecture — `demo.py`

```mermaid
graph TB
    subgraph Gradio Blocks App
        T1[Tab 1: Analyze Headline]
        T2[Tab 2: Batch Analysis]
        T3[Tab 3: Model Info]
    end

    subgraph Backend
        MODELS_DICT[MODELS dict<br>4 HF pipelines]
        PREDICT[run_prediction]
        SHAP_PLOT[get_shap_plot]
        BATCH[batch_analyze]
    end

    T1 --> |text + model| PREDICT
    PREDICT --> |label + confidence| T1
    T1 --> |opt. SHAP| SHAP_PLOT
    SHAP_PLOT --> T1
    T2 --> |CSV file| BATCH
    BATCH --> T2
    T3 --> |static markdown + YAML metrics| T3
```

### 9.2 Tab Details

| Tab | Name | Functionality |
|---|---|---|
| **Tab 1** | 🔍 Analyze Headline | Single headline → prediction + probability bar + optional SHAP plot |
| **Tab 2** | 📋 Batch Analysis | Upload CSV → bulk prediction → downloadable results CSV |
| **Tab 3** | ℹ️ Model & Dataset Info | Architecture comparison, training config, and test-set metrics table |

### 9.3 UI Design

- **Theme:** Dark mode (`#0f172a` / `#1e293b` / Slate palette)
- **Styling:** Custom CSS with glassmorphism-inspired cards, gradient buttons, smooth transitions
- **Gradio Theme:** `gr.themes.Base` with `violet` primary and `slate` neutral hues
- **Font:** Inter (via CSS)

### 9.4 Model Loading Strategy

On startup, `load_all_models()` attempts to load all 4 combinations:
- `distilbert_kaggle`, `distilbert_liar`, `bert_kaggle`, `bert_liar`

Missing models are gracefully skipped (warning logged, UI shows error message).

---

## 10. Configuration Management

All hyperparameters and paths are centralized in [`config.yaml`](config.yaml):

```yaml
data:           # Dataset paths, max_length, split ratios, seed
models:         # Model names (HF hub IDs) and output directories
training:       # Epochs, LR, batch size, warmup, fp16, etc.
outputs:        # Paths for results, figures, reports
explainability: # SHAP sample counts and display limits
demo:           # Gradio port, default model, share toggle
```

Every module loads config via:
```python
def load_config(path="config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)
```

This is duplicated in `train.py`, `evaluate.py`, `explain.py`, and `utils.py` for standalone CLI use. The Gradio demo imports `load_config` from `src.utils`.

---

## 11. Orchestration — `run_pipeline.py`

The top-level orchestrator runs the entire pipeline sequentially:

```mermaid
graph TD
    START[run_pipeline.py] --> DL[1. Download Kaggle Data]
    DL --> PP[2. Preprocess All Datasets]
    PP --> T1[3. Train DistilBERT × Kaggle]
    T1 --> T2[4. Train DistilBERT × LIAR]
    T2 --> T3[5. Train BERT × Kaggle]
    T3 --> T4[6. Train BERT × LIAR]
    T4 --> E1[7. Evaluate All Models]
    E1 --> E2[8. Model Comparison Table]
    E2 --> S1[9. SHAP Summaries]
    S1 --> DEMO[10. Launch Gradio Demo]
```

**CLI flags:**

| Flag | Effect |
|---|---|
| `--skip-download` | Skip Kaggle download (data already present) |
| `--skip-train` | Skip training if `best_model/` already exists |
| `--models bert` | Train only BERT |
| `--datasets kaggle` | Train only on Kaggle |
| `--no-demo` | Don't launch Gradio at the end |

Each step is run as a subprocess via `subprocess.run(check=True)`, ensuring isolation and clean error reporting.

---

## 12. Dependency Stack

| Layer | Package | Version | Purpose |
|---|---|---|---|
| **Deep Learning** | `torch` | ≥ 2.0.0 | Core tensor operations, GPU support |
| **NLP** | `transformers` | ≥ 4.38.0 | Pretrained models, Trainer API |
| **NLP** | `datasets` | ≥ 2.18.0 | HuggingFace datasets loading |
| **NLP** | `sentencepiece` | ≥ 0.1.99 | Tokenizer backend |
| **Training** | `accelerate` | ≥ 0.27.0 | Mixed precision, multi-GPU |
| **ML Utilities** | `scikit-learn` | ≥ 1.4.0 | Class weights, metrics, splitting |
| **Data** | `pandas` | ≥ 2.0.0 | DataFrame operations |
| **Data** | `numpy` | ≥ 1.24.0 | Numerical computing |
| **Visualization** | `matplotlib` | ≥ 3.7.0 | Plot generation |
| **Visualization** | `seaborn` | ≥ 0.12.0 | Statistical plots |
| **Explainability** | `shap` | ≥ 0.44.0 | SHAP token importance |
| **Explainability** | `lime` | ≥ 0.2.0.1 | LIME (available, not currently used) |
| **Demo** | `gradio` | ≥ 4.20.0 | Interactive web UI |
| **Config** | `pyyaml` | ≥ 6.0 | YAML config parsing |
| **Utilities** | `tqdm` | ≥ 4.65.0 | Progress bars |
| **Utilities** | `evaluate` | ≥ 0.4.0 | HuggingFace evaluate metrics |
| **Data Download** | `kaggle` | ≥ 1.6.0 | Kaggle API client |

---

## 13. Data Flow Diagram

```mermaid
flowchart LR
    subgraph External
        KAG[(Kaggle API)]
        UCSB[(UCSB Server)]
    end

    subgraph Ingestion
        DL[download_kaggle.py]
        RAW[(data/raw/)]
    end

    subgraph Preprocessing
        DP[data_preprocessing.py]
        PROC[(data/processed/<br>train/val/test.csv)]
    end

    subgraph Training
        TR[train.py]
        CKPT[(models/<br>best_model/)]
        METRICS[(outputs/results/<br>*.yaml)]
    end

    subgraph Evaluation
        EV[evaluate.py]
        FIG[(outputs/figures/<br>*.png)]
        RPT[(outputs/reports/<br>comparison.csv)]
    end

    subgraph Explainability
        EX[explain.py]
        SHAP_FIG[(outputs/figures/<br>shap_*.png)]
    end

    subgraph Serving
        DEMO[demo.py]
        USER((User))
    end

    KAG --> DL --> RAW
    UCSB --> RAW
    RAW --> DP --> PROC
    PROC --> TR --> CKPT
    TR --> METRICS
    CKPT --> EV --> FIG
    EV --> RPT
    CKPT --> EX --> SHAP_FIG
    CKPT --> DEMO
    USER <--> DEMO
```

---

## 14. Component Interaction Diagram

```mermaid
graph TD
    subgraph src/
        UTILS[utils.py<br>load_config, clean_text,<br>get_device, resolve_model_dir,<br>format_prediction, set_seed]
        DATA[data_preprocessing.py<br>clean_text, load_kaggle,<br>load_liar, preprocess,<br>split, save/load]
        TRAIN[train.py<br>WeightedLossTrainer,<br>tokenise, compute_metrics]
        EVAL[evaluate.py<br>predict, plot_confusion,<br>plot_roc, compare_models]
        EXPLAIN[explain.py<br>FraudSpotterExplainer,<br>plot_text_importance,<br>summary_plot]
    end

    subgraph app/
        DEMO[demo.py<br>Gradio UI, run_prediction,<br>get_shap_plot, batch_analyze]
    end

    CONFIG[config.yaml]

    CONFIG --> UTILS
    CONFIG --> DATA
    CONFIG --> TRAIN
    CONFIG --> EVAL
    CONFIG --> EXPLAIN

    UTILS --> DEMO
    EXPLAIN -.->|FraudSpotterExplainer| DEMO
    EVAL -.->|evaluate_model| DEMO

    DATA --> TRAIN
    TRAIN --> EVAL
    TRAIN --> EXPLAIN
```

> **Legend:**  
> Solid arrows = direct import / function call  
> Dashed arrows = optional / indirect usage

---

*This document reflects the current architecture of FraudSpotter as implemented in the CSE472 project repository.*
