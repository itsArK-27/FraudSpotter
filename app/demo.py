"""
FraudSpotter — Gradio Interactive Demo
=======================================
A polished, multi-tab Gradio interface that:
  Tab 1 — Analyze:     User enters a headline → live prediction + SHAP viz
  Tab 2 — Batch:       Upload a CSV of headlines → bulk analysis with download
  Tab 3 — Model Info:  Shows architecture summary, training metrics, dataset info

Launch:
    python app/demo.py
    python app/demo.py --config config.yaml --share
"""

import argparse
import sys
import os
import logging
import yaml
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import gradio as gr
import torch
from pathlib import Path
from typing import Optional
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    pipeline as hf_pipeline,
)

# Add project root to path so src.* imports work
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import clean_text, load_config, resolve_model_dir, format_prediction

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ─── Global State ─────────────────────────────────────────────────────────────

CFG: dict       = {}
MODELS: dict    = {}          # key: "{model_key}_{dataset}" → HF pipeline
EXPLAINER       = None        # lazy-loaded SHAP explainer


def load_all_models(cfg: dict) -> dict:
    """Load available fine-tuned models into pipelines."""
    device = 0 if torch.cuda.is_available() else -1
    loaded = {}
    for model_key in ["distilbert", "bert"]:
        for dataset in ["kaggle", "liar"]:
            try:
                model_dir = resolve_model_dir(cfg, model_key, dataset)
                pipe = hf_pipeline(
                    "text-classification",
                    model=str(model_dir),
                    tokenizer=str(model_dir),
                    device=device,
                    top_k=None,          # replaces deprecated return_all_scores=True
                    truncation=True,
                    max_length=cfg["data"]["max_length"],
                )
                key = f"{model_key}_{dataset}"
                loaded[key] = pipe
                logger.info(f"Loaded model: {key}")
            except FileNotFoundError as e:
                logger.warning(str(e))
    return loaded


# ─── Prediction ───────────────────────────────────────────────────────────────

def run_prediction(text: str, model_key: str) -> tuple:
    """
    Run prediction and return (label, confidence, scores_dict).
    """
    if model_key not in MODELS:
        return "Model not found", 0.0, {}

    text   = clean_text(text)
    raw = MODELS[model_key]([text])
    # top_k=None returns list-of-lists; flatten if needed
    result = raw[0] if isinstance(raw[0], list) else raw
    # map label → score
    scores = {r["label"]: r["score"] for r in result}

    # Model label names may be LABEL_0/LABEL_1 or FAKE/REAL
    label_0_key = next((k for k in scores if "0" in k or k == "FAKE"), None)
    label_1_key = next((k for k in scores if "1" in k or k == "REAL"), None)

    prob_real = scores.get(label_1_key, scores.get("REAL", 0.5))
    label     = "REAL" if prob_real >= 0.5 else "FAKE"
    confidence = prob_real if label == "REAL" else 1 - prob_real

    return label, confidence, {"FAKE": 1 - prob_real, "REAL": prob_real}


# ─── SHAP Plot ────────────────────────────────────────────────────────────────

def get_shap_plot(text: str, model_key: str) -> Optional[plt.Figure]:
    """
    Generate a SHAP token-importance bar chart for a single input.
    Returns a matplotlib Figure, or None on error.
    """
    try:
        import shap
        if model_key not in MODELS:
            return None

        pipe = MODELS[model_key]
        text = clean_text(text)

        def predict_fn(texts):
            raw_results = pipe(list(texts))
            probs = []
            for res in raw_results:
                # top_k=None returns list-of-lists; flatten if needed
                items = res if isinstance(res, list) else [res]
                sc = {r["label"]: r["score"] for r in items}
                label_1 = next((k for k in sc if "1" in k or k == "REAL"), None)
                prob_real = sc.get(label_1, 0.5)
                probs.append([1 - prob_real, prob_real])
            return np.array(probs)

        explainer   = shap.Explainer(predict_fn, shap.maskers.Text(r"\W+"))
        shap_values = explainer([text])

        tokens = shap_values.data[0]
        values = shap_values.values[0, :, 1]   # REAL class

        sorted_idx     = np.argsort(np.abs(values))[::-1][:15]
        sorted_tokens  = [tokens[i] for i in sorted_idx]
        sorted_values  = values[sorted_idx]

        colors = ["#22c55e" if v > 0 else "#ef4444" for v in sorted_values]

        fig, ax = plt.subplots(figsize=(7, 4.5))
        fig.patch.set_facecolor("#0f172a")
        ax.set_facecolor("#1e293b")
        ax.barh(range(len(sorted_tokens)), sorted_values, color=colors, edgecolor="none", height=0.6)
        ax.set_yticks(range(len(sorted_tokens)))
        ax.set_yticklabels(sorted_tokens, fontsize=10, color="#e2e8f0")
        ax.axvline(0, color="#64748b", linewidth=1, linestyle="--")
        ax.set_xlabel("SHAP value  →  impact on REAL prediction", fontsize=10, color="#94a3b8")
        ax.set_title("Token-Level SHAP Importance", fontsize=12, fontweight="bold", color="#f8fafc", pad=12)
        ax.invert_yaxis()
        ax.tick_params(colors="#94a3b8")
        for spine in ax.spines.values():
            spine.set_edgecolor("#334155")
        plt.tight_layout()
        return fig

    except Exception as e:
        logger.warning(f"SHAP plot failed: {e}")
        return None


# ─── Confidence Bar Figure ────────────────────────────────────────────────────

def confidence_bar(label: str, prob_real: float) -> plt.Figure:
    """Small horizontal bar showing REAL vs FAKE probability."""
    prob_fake = 1 - prob_real
    fig, ax = plt.subplots(figsize=(5, 0.9))
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")
    ax.barh([0], [prob_real],  color="#22c55e", height=0.5, label="REAL")
    ax.barh([0], [prob_fake],  left=[prob_real], color="#ef4444", height=0.5, label="FAKE")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.5, 0.5)
    ax.axis("off")
    ax.legend(loc="upper right", fontsize=8, framealpha=0, labelcolor="white", ncol=2)
    real_pct = f"{prob_real*100:.1f}% REAL"
    fake_pct = f"{prob_fake*100:.1f}% FAKE"
    ax.text(prob_real / 2, 0, real_pct, ha="center", va="center", fontsize=8, color="white", fontweight="bold")
    ax.text(prob_real + prob_fake / 2, 0, fake_pct, ha="center", va="center", fontsize=8, color="white", fontweight="bold")
    plt.tight_layout(pad=0.2)
    return fig


# ─── Gradio Handlers ──────────────────────────────────────────────────────────

def analyze_headline(text: str, model_choice: str, run_shap: bool):
    if not text.strip():
        return (
            gr.update(value="⚠️ Please enter a headline.", visible=True),
            None,
            None,
        )

    # Map display name → key
    key_map = {
        "DistilBERT (Kaggle)":  "distilbert_kaggle",
        "DistilBERT (LIAR)":    "distilbert_liar",
        "BERT (Kaggle)":        "bert_kaggle",
        "BERT (LIAR)":          "bert_liar",
    }
    model_key = key_map.get(model_choice, "distilbert_kaggle")

    if model_key not in MODELS:
        return (
            gr.update(value=f"❌ Model **{model_choice}** is not trained yet. Run `train.py` first.", visible=True),
            None,
            None,
        )

    label, confidence, scores = run_prediction(text, model_key)

    emoji     = "✅" if label == "REAL" else "🚨"
    label_md  = f"### {emoji} Prediction: **{label}**\nConfidence: **{confidence*100:.1f}%**"

    prob_real = scores.get("REAL", 0.5)
    conf_fig  = confidence_bar(label, prob_real)

    shap_fig  = get_shap_plot(text, model_key) if run_shap else None

    return label_md, conf_fig, shap_fig


def batch_analyze(file: gr.File, model_choice: str):
    if file is None:
        return None, "Please upload a CSV file."

    key_map = {
        "DistilBERT (Kaggle)":  "distilbert_kaggle",
        "DistilBERT (LIAR)":    "distilbert_liar",
        "BERT (Kaggle)":        "bert_kaggle",
        "BERT (LIAR)":          "bert_liar",
    }
    model_key = key_map.get(model_choice, "distilbert_kaggle")

    try:
        df = pd.read_csv(file.name)
        if "text" not in df.columns:
            # Try first column
            df = df.rename(columns={df.columns[0]: "text"})

        labels, confidences, prob_reals = [], [], []
        for text in df["text"].tolist():
            lbl, conf, scores = run_prediction(str(text), model_key)
            labels.append(lbl)
            confidences.append(f"{conf*100:.1f}%")
            prob_reals.append(round(scores.get("REAL", 0.5), 4))

        df["Prediction"]    = labels
        df["Confidence"]    = confidences
        df["Prob_REAL"]     = prob_reals

        import tempfile
        out_path = str(Path(tempfile.gettempdir()) / "fraudspotter_results.csv")
        df.to_csv(out_path, index=False)
        preview = df[["text", "Prediction", "Confidence"]].head(20)
        return preview, out_path

    except Exception as e:
        return None, f"Error: {e}"


# ─── Gradio UI ────────────────────────────────────────────────────────────────

CSS = """
/* Global dark theme */
:root {
    --primary: #6366f1;
    --primary-light: #818cf8;
    --success: #22c55e;
    --danger: #ef4444;
    --bg: #0f172a;
    --surface: #1e293b;
    --border: #334155;
    --text: #f8fafc;
    --text-muted: #94a3b8;
}

body, .gradio-container {
    background: var(--bg) !important;
    color: var(--text) !important;
    font-family: 'Inter', sans-serif !important;
}

.gradio-container {
    max-width: 1100px !important;
    margin: 0 auto !important;
}

/* Header */
.header-container {
    text-align: center;
    padding: 2rem 1rem 1rem;
    background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
    border-radius: 16px;
    margin-bottom: 1.5rem;
    border: 1px solid var(--border);
}

.header-title {
    font-size: 2.6rem;
    font-weight: 800;
    background: linear-gradient(90deg, #818cf8, #a78bfa, #f472b6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0;
    letter-spacing: -0.5px;
}

.header-subtitle {
    color: var(--text-muted);
    font-size: 1.05rem;
    margin-top: 0.4rem;
}

/* Tabs */
.tab-nav { border-bottom: 1px solid var(--border) !important; }
.tab-nav button {
    color: var(--text-muted) !important;
    font-weight: 500 !important;
    font-size: 0.95rem !important;
    transition: color 0.2s !important;
}
.tab-nav button.selected {
    color: var(--primary-light) !important;
    border-bottom: 2px solid var(--primary-light) !important;
}

/* Input elements */
textarea, input[type="text"] {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    color: var(--text) !important;
    font-size: 1rem !important;
}

textarea:focus, input[type="text"]:focus {
    border-color: var(--primary) !important;
    box-shadow: 0 0 0 3px rgba(99,102,241,0.2) !important;
}

/* Buttons */
.primary-btn {
    background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
    border: none !important;
    border-radius: 10px !important;
    color: white !important;
    font-weight: 600 !important;
    font-size: 1rem !important;
    padding: 0.75rem 2rem !important;
    transition: all 0.2s ease !important;
    cursor: pointer !important;
}
.primary-btn:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 20px rgba(99,102,241,0.4) !important;
}

/* Result card */
.result-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1rem 1.25rem;
}

/* Markdown output */
.markdown-body {
    background: transparent !important;
    color: var(--text) !important;
}

/* Info boxes */
.info-box {
    background: #1e293b;
    border-left: 3px solid #6366f1;
    border-radius: 8px;
    padding: 0.75rem 1rem;
    margin: 0.5rem 0;
    font-size: 0.9rem;
    color: var(--text-muted);
}
"""


def build_model_info_tab(cfg: dict) -> gr.Column:
    results_dir = Path(cfg["outputs"]["results_dir"])
    rows = []
    for f in results_dir.glob("*_results.yaml"):
        with open(f) as fp:
            d = yaml.safe_load(fp)
        rows.append({
            "Model":    d.get("model", "?"),
            "Dataset":  d.get("dataset", "?"),
            "Accuracy": f"{d.get('eval_accuracy', 0)*100:.2f}%",
            "F1":       f"{d.get('eval_f1', 0):.4f}",
            "Precision":f"{d.get('eval_precision', 0):.4f}",
            "Recall":   f"{d.get('eval_recall', 0):.4f}",
        })

    with gr.Column():
        gr.Markdown("""
## 📊 FraudSpotter — Model Details

### 🏗️ Architecture
| Property | DistilBERT | BERT |
|---|---|---|
| Parameters | ~66M | ~110M |
| Layers | 6 | 12 |
| Hidden Size | 768 | 768 |
| Inference Speed | ~2× faster | Baseline |

### 📂 Datasets
| Dataset | Domain | Size | Balance |
|---|---|---|---|
| **Kaggle Fake News** | News articles | ~44K | ~50/50 |
| **LIAR** | Political statements | ~12.8K | ~60/40 |

### ⚙️ Training Config
- **Epochs:** 4 (with early stopping, patience=2)
- **LR:** 2e-5 with linear warmup (10%)
- **Batch Size:** 16 (+ gradient accumulation ×2)
- **Loss:** Weighted cross-entropy (class-balanced)
- **Optimizer:** AdamW + weight decay 0.01
        """)

        if rows:
            gr.Markdown("### 🏆 Evaluation Results (Test Set)")
            gr.DataFrame(pd.DataFrame(rows), interactive=False)


def create_demo(cfg: dict) -> gr.Blocks:
    available_models = list(MODELS.keys())
    model_display_map = {
        "distilbert_kaggle": "DistilBERT (Kaggle)",
        "distilbert_liar":   "DistilBERT (LIAR)",
        "bert_kaggle":       "BERT (Kaggle)",
        "bert_liar":         "BERT (LIAR)",
    }
    model_choices = [model_display_map[k] for k in available_models if k in model_display_map]
    if not model_choices:
        model_choices = ["No models trained yet — run train.py first"]

    with gr.Blocks(
        css=CSS,
        title="FraudSpotter — Fake News Detector",
    ) as demo:

        # ── Header ───────────────────────────────────────────────────
        gr.HTML("""
        <div class="header-container">
            <h1 class="header-title">🔍 FraudSpotter</h1>
            <p class="header-subtitle">
                AI-powered fake news & deepfake headline detection · Powered by BERT &amp; DistilBERT
            </p>
        </div>
        """)

        with gr.Tabs():

            # ── Tab 1: Analyze ────────────────────────────────────────
            with gr.TabItem("🔍 Analyze Headline"):
                with gr.Row():
                    with gr.Column(scale=3):
                        txt_input = gr.Textbox(
                            label="📰 News Headline or Short Article Snippet",
                            placeholder="e.g. Scientists discover new method to reverse aging...",
                            lines=4,
                            elem_id="headline-input",
                        )
                        with gr.Row():
                            model_dd = gr.Dropdown(
                                choices=model_choices,
                                value=model_choices[0],
                                label="🤖 Select Model",
                                elem_id="model-select",
                            )
                            shap_cb = gr.Checkbox(
                                value=True,
                                label="⚡ Generate SHAP Explanation",
                                info="Adds ~10s — shows which words drove the prediction",
                            )
                        analyze_btn = gr.Button(
                            "Analyze", variant="primary", elem_classes=["primary-btn"]
                        )

                    with gr.Column(scale=2):
                        result_md  = gr.Markdown(elem_classes=["result-card"])
                        conf_plot  = gr.Plot(label="Probability Split")

                shap_plot = gr.Plot(label="SHAP Token Importance")

                # Examples
                gr.Examples(
                    examples=[
                        ["NASA confirms water on Mars in groundbreaking announcement", "DistilBERT (Kaggle)", True],
                        ["BREAKING: President signs secret bill to ban all social media", "DistilBERT (Kaggle)", True],
                        ["Government launches new initiative to improve rural healthcare", "DistilBERT (Kaggle)", True],
                        ["Aliens already living among us, leaked Pentagon documents reveal", "DistilBERT (Kaggle)", True],
                        ["Federal Reserve raises interest rates by 0.25 basis points", "DistilBERT (Kaggle)", False],
                    ],
                    inputs=[txt_input, model_dd, shap_cb],
                    label="📌 Try These Examples",
                )

                analyze_btn.click(
                    fn=analyze_headline,
                    inputs=[txt_input, model_dd, shap_cb],
                    outputs=[result_md, conf_plot, shap_plot],
                )

            # ── Tab 2: Batch ──────────────────────────────────────────
            with gr.TabItem("📋 Batch Analysis"):
                gr.Markdown("""
**Upload a CSV file** with a column named `text` (or use the first column).
The tool will classify each row and return a downloadable results CSV.
                """)
                with gr.Row():
                    batch_file = gr.File(label="📂 Upload CSV", file_types=[".csv"])
                    batch_model = gr.Dropdown(
                        choices=model_choices,
                        value=model_choices[0],
                        label="🤖 Model",
                    )
                batch_btn    = gr.Button("Run Batch Analysis", variant="primary", elem_classes=["primary-btn"])
                batch_table  = gr.DataFrame(label="Preview (first 20 rows)")
                batch_dl     = gr.File(label="⬇️ Download Full Results CSV")

                batch_btn.click(
                    fn=batch_analyze,
                    inputs=[batch_file, batch_model],
                    outputs=[batch_table, batch_dl],
                )

            # ── Tab 3: Model Info ─────────────────────────────────────
            with gr.TabItem("ℹ️ Model & Dataset Info"):
                build_model_info_tab(cfg)

    return demo


# ─── Entry Point ──────────────────────────────────────────────────────────────

def main():
    global CFG, MODELS

    parser = argparse.ArgumentParser(description="Launch FraudSpotter Gradio demo")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--share", action="store_true", help="Create public Gradio link")
    args = parser.parse_args()

    CFG    = load_config(args.config)
    MODELS = load_all_models(CFG)

    if not MODELS:
        logger.warning(
            "No trained models found — demo will show placeholder messages.\n"
            "Run: python src/train.py --model distilbert --dataset kaggle"
        )

    demo = create_demo(CFG)
    demo.launch(
        server_port=CFG["demo"]["server_port"],
        share=args.share or CFG["demo"]["share"],
        inbrowser=True,
        theme=gr.themes.Base(
            primary_hue=gr.themes.colors.violet,
            neutral_hue=gr.themes.colors.slate,
        ),
    )


if __name__ == "__main__":
    main()
