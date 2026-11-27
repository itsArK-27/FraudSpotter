# 🔍 FraudSpotter — Fake/Deepfake News Headline Detector

> **Course:** CSE472 — Deep Learning for Natural Language Processing  
> **CA2 Project** | Max Marks: 30

---

## 📋 Overview

FraudSpotter is an AI-powered fake news detection system that fine-tunes **BERT** and **DistilBERT** transformers for binary classification of news headlines and short articles. It features token-level **SHAP explainability** and an interactive **Gradio demo**.

---

## 🗂️ Project Structure

```
CSE472/
├── config.yaml                  ← Central configuration (all hyperparameters)
├── requirements.txt             ← Python dependencies
├── run_pipeline.py              ← One-shot end-to-end runner
│
├── data/
│   ├── download_kaggle.py       ← Downloads Kaggle dataset via API
│   ├── raw/                     ← Raw downloaded data (not committed)
│   └── processed/               ← Cleaned, split CSVs
│
├── src/
│   ├── data_preprocessing.py   ← Text cleaning, label mapping, train/val/test splits
│   ├── train.py                 ← HuggingFace Trainer fine-tuning pipeline
│   ├── evaluate.py              ← Confusion matrix, ROC-AUC, comparison table
│   ├── explain.py               ← SHAP token-importance explainability
│   └── utils.py                 ← Shared helpers
│
├── app/
│   └── demo.py                  ← Gradio interactive demo (3 tabs)
│
├── notebooks/
│   └── analysis.py              ← EDA + evaluation + SHAP notebook (jupytext %)
│
├── models/                      ← Saved model checkpoints (not committed)
└── outputs/
    ├── figures/                 ← Confusion matrices, ROC curves, SHAP plots
    ├── results/                 ← Per-model YAML result files
    └── reports/                 ← model_comparison.csv
```

---

## ⚡ Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Download Data

**Option A — Kaggle API (recommended):**
```bash
# Set up credentials: copy .env.example to .env and fill in your Kaggle API key
# (or place your kaggle.json in ~/.kaggle/kaggle.json)
cp .env.example .env

python data/download_kaggle.py
```

**Option B — Manual:**
Download [`clmentbisaillon/fake-and-real-news-dataset`](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset) from Kaggle, unzip into `data/raw/kaggle/` (must contain `True.csv` and `Fake.csv`).

The LIAR dataset is downloaded automatically from HuggingFace Hub during preprocessing.

### 3. Preprocess Data

```bash
python src/data_preprocessing.py
```

### 4. Fine-Tune Models

```bash
# DistilBERT on Kaggle (fastest, ~30 min on GPU)
python src/train.py --model distilbert --dataset kaggle

# BERT on Kaggle
python src/train.py --model bert --dataset kaggle

# DistilBERT on LIAR (generalization study)
python src/train.py --model distilbert --dataset liar

# BERT on LIAR
python src/train.py --model bert --dataset liar
```

### 5. Evaluate

```bash
# Single model evaluation (confusion matrix + ROC)
python src/evaluate.py --model distilbert --dataset kaggle

# All models comparison table
python src/evaluate.py --compare
```

### 6. SHAP Explainability

```bash
# Summary plot over 50 test samples
python src/explain.py --model distilbert --dataset kaggle --n_samples 50

# Explain a single headline
python src/explain.py --model distilbert --dataset kaggle \
  --text "Scientists discover new method to reverse aging"
```

### 7. Launch Interactive Interface

```bash
# Launch modern full-screen React Enterprise Suite (Recommended):
python app/api_server.py
# → Opens at http://localhost:7860

# Or launch Gradio demo:
python app/demo.py
# → Opens at http://localhost:7860
```

For frontend developers developing with Vite hot-module reload:
```bash
cd frontend
npm install
npm run dev
# → Vite dev server at http://localhost:5173 (proxies /api to FastAPI)
```

### 🚀 Run Everything at Once

```bash
python run_pipeline.py            # runs pipeline and launches React suite
python run_pipeline.py --ui gradio # runs pipeline and launches Gradio
```

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Deep Learning | PyTorch |
| NLP Models | HuggingFace Transformers (BERT, DistilBERT) |
| Training API | HuggingFace Trainer |
| Explainability | SHAP (KernelSHAP via Text masker) |
| Modern Frontend | React 19 + Vite (Full-screen Glassmorphism UI) |
| API Backend | FastAPI + Uvicorn |
| Classic Demo UI | Gradio 4.x |
| Data | Kaggle Fake News + LIAR dataset (HF Hub) |

---

## 🤖 Models

| Model | Params | Notes |
|---|---|---|
| `bert-base-uncased` | ~110M | Higher accuracy, slower inference |
| `distilbert-base-uncased` | ~66M | ~2× faster, ~97% of BERT performance |

Both models are fine-tuned with:
- Class-weighted cross-entropy loss (handles imbalance)
- AdamW optimizer + linear warmup (10%)
- Early stopping (patience = 2 epochs)
- Mixed precision training (fp16, GPU only)

---

## 📊 Evaluation Metrics

- **Accuracy** — overall correct classifications
- **Precision / Recall / F1** — per-class and macro-averaged
- **ROC-AUC** — discrimination ability
- **Confusion Matrix** — error analysis

Results are saved to `outputs/results/` and `outputs/reports/model_comparison.csv`.

---

## 🔍 SHAP Explainability

FraudSpotter uses [SHAP](https://shap.readthedocs.io/) with a `Text` masker (word-level perturbation) to assign each input token an importance score:

- **Positive SHAP value** → pushes toward REAL prediction
- **Negative SHAP value** → pushes toward FAKE prediction

Plots are saved to `outputs/figures/<model>_<dataset>/shap_*.png`.

---

## 📂 Datasets

### Kaggle Fake News Detection
- **Source:** [Kaggle](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset)
- **Size:** ~44K articles (Real + Fake)
- **Label:** Binary — Real (1) / Fake (0)
- **Input:** Headline + first 200 chars of body

### LIAR Dataset
- **Source:** [HuggingFace Hub](https://huggingface.co/datasets/liar)
- **Size:** ~12.8K political statements
- **Labels:** 6-way binarised to Real/Fake
  - Real: `true`, `mostly-true`, `half-true`
  - Fake: `barely-true`, `false`, `pants-fire`

---

## ⚙️ Configuration

All hyperparameters are centralized in [`config.yaml`](config.yaml). Key settings:

```yaml
training:
  epochs: 4
  learning_rate: 2.0e-5
  batch_size: 16
  fp16: true          # ← set false for CPU training
```

---

## 📁 `.gitignore` Recommendations

```
data/raw/
models/
outputs/
__pycache__/
*.pyc
.env
```

---

## 📊 Evaluation Rubrics (CA2)

| Component | Marks | Status |
|---|---|---|
| Report | 10 | — |
| Implementation | 10 | ✅ Complete |
| Viva | 10 | — |
| **Total** | **30** | |

---

## 🌐 Real-World Verification Suite

FraudSpotter extends the core BERT/DistilBERT style classifier into a 3-layer verification pipeline:

1. **Layer 1 — Style & Linguistic Classifier:** Fine-tuned BERT / DistilBERT + SHAP / salience highlights.
2. **Layer 2 — Evidence Retrieval (`src/evidence_service.py`):** Google Fact Check Tools API, NewsAPI corroboration, and local Sentence-BERT claim similarity store.
3. **Layer 3 — Evidence-Backed LLM Judge (`src/groq_service.py`):** Synthesizes style signals + retrieved evidence into a cited verdict and credibility grade (`A`–`F`).

### Unified Endpoint
- `POST /api/verify` — Runs all 3 layers (supports `skip_evidence` and `skip_llm_judge` flags) and is surfaced in the React UI via **Deep Verify** (`VerifyReportCard.jsx`).

### Delivery Channels & Deployment
- **Telegram Bot (`bots/telegram_bot.py`):** Quick scan on plain messages, full 3-layer report on `/verify <headline>`.
- **WhatsApp Bot (`bots/whatsapp_bot.py`):** Twilio webhook mounted at `POST /api/whatsapp/webhook` and `GET /api/whatsapp/status`.
- **Chrome Extension (`extension/`):** Manifest V3 extension injecting inline trust badges and a detail popup on news/social headlines.
- **Cloud Deployment (`Dockerfile`, `railway.toml`, `render.yaml`, `deploy.sh`):** Multi-stage container build with optional Hugging Face Hub model fallback (`HF_MODEL_NAMESPACE`).
