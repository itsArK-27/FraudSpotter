"""
FraudSpotter — Model Evaluation & Visualization
================================================
Generates full evaluation reports including:
  - Classification report (precision, recall, F1 per class)
  - Confusion matrix plot
  - ROC-AUC curve
  - Model comparison table (BERT vs DistilBERT, Kaggle vs LIAR)

Usage:
    python src/evaluate.py --model bert     --dataset kaggle
    python src/evaluate.py --model distilbert --dataset liar
    python src/evaluate.py --compare   # generates comparison table
"""

import os
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import argparse
import logging
import yaml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

plt.style.use("seaborn-v0_8-darkgrid")
COLORS = ["#4361ee", "#f72585"]


def load_config(path: str = "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ─── Inference ────────────────────────────────────────────────────────────────

def predict(model_dir: str, texts: list[str], max_length: int, batch_size: int = 16):
    """
    Run inference on a list of texts.

    Returns:
        preds  — predicted class indices (0 or 1)
        probs  — softmax probabilities for class 1 (real)
    """
    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model     = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    model.eval()

    all_probs = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        enc   = tokenizer(batch, truncation=True, max_length=max_length,
                          padding=True, return_tensors="pt").to(device)
        with torch.no_grad():
            logits = model(**enc).logits
        probs = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
        all_probs.extend(probs)

    all_probs = np.array(all_probs)
    preds     = (all_probs >= 0.5).astype(int)
    return preds, all_probs


# ─── Plots ────────────────────────────────────────────────────────────────────

def plot_confusion_matrix(y_true, y_pred, title: str, save_path: Path):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Fake", "Real"],
        yticklabels=["Fake", "Real"],
        ax=ax,
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual", fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    logger.info(f"Confusion matrix saved → {save_path}")


def plot_roc_curve(y_true, y_probs, title: str, save_path: Path):
    fpr, tpr, _ = roc_curve(y_true, y_probs)
    auc          = roc_auc_score(y_true, y_probs)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, color=COLORS[0], lw=2, label=f"AUC = {auc:.4f}")
    ax.plot([0, 1], [0, 1], color="grey", linestyle="--", lw=1)
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(fontsize=11)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    logger.info(f"ROC curve saved → {save_path}")
    return auc


# ─── Full Evaluation ──────────────────────────────────────────────────────────

def evaluate_model(model_key: str, dataset_name: str, cfg: dict) -> dict:
    data_cfg    = cfg["data"]
    model_cfg   = cfg["models"][model_key]
    outputs_cfg = cfg["outputs"]

    model_dir  = Path(model_cfg["output_dir"]) / dataset_name / "best_model"
    figures_dir = Path(outputs_cfg["figures_dir"]) / f"{model_key}_{dataset_name}"
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Load test data
    test_csv = Path(data_cfg["processed_dir"]) / dataset_name / "test.csv"
    df_test  = pd.read_csv(test_csv)
    texts    = df_test["text"].tolist()
    y_true   = df_test["label"].values

    logger.info(f"Running inference: {model_cfg['name']} / {dataset_name}")
    preds, probs = predict(str(model_dir), texts, data_cfg["max_length"])

    # Classification report
    report = classification_report(y_true, preds, target_names=["Fake", "Real"], output_dict=True)
    logger.info("\n" + classification_report(y_true, preds, target_names=["Fake", "Real"]))

    # Plots
    title = f"{model_cfg['name']} — {dataset_name.upper()}"
    plot_confusion_matrix(y_true, preds,  title, figures_dir / "confusion_matrix.png")
    auc = plot_roc_curve(y_true, probs,   title, figures_dir / "roc_curve.png")

    metrics = {
        "model":     model_cfg["name"],
        "dataset":   dataset_name,
        "accuracy":  report["accuracy"],
        "precision": report["Real"]["precision"],
        "recall":    report["Real"]["recall"],
        "f1":        report["Real"]["f1-score"],
        "roc_auc":   auc,
    }
    return metrics


# ─── Comparison Table ─────────────────────────────────────────────────────────

def compare_models(cfg: dict):
    """Generate a side-by-side comparison table for all trained models."""
    rows = []
    for model_key in ["bert", "distilbert"]:
        for dataset_name in ["kaggle", "liar"]:
            best_dir = Path(cfg["models"][model_key]["output_dir"]) / dataset_name / "best_model"
            if not best_dir.exists():
                logger.warning(f"Model not found: {best_dir}, skipping.")
                continue
            metrics = evaluate_model(model_key, dataset_name, cfg)
            rows.append(metrics)

    if not rows:
        logger.error("No trained models found. Run train.py first.")
        return

    df = pd.DataFrame(rows)
    df = df.round(4)
    reports_dir = Path(cfg["outputs"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    out_path = reports_dir / "model_comparison.csv"
    df.to_csv(out_path, index=False)
    logger.info(f"\nModel Comparison:\n{df.to_string(index=False)}")
    logger.info(f"Comparison table saved → {out_path}")


# ─── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate FraudSpotter models")
    parser.add_argument("--model",   choices=["bert", "distilbert"], default="distilbert")
    parser.add_argument("--dataset", choices=["kaggle", "liar"],     default="kaggle")
    parser.add_argument("--compare", action="store_true",
                        help="Run full comparison across all trained models")
    parser.add_argument("--config",  default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)

    if args.compare:
        compare_models(cfg)
    else:
        evaluate_model(args.model, args.dataset, cfg)
