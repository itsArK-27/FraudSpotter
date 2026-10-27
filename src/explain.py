"""
FraudSpotter — SHAP Explainability Module
=========================================
Provides token-level SHAP analysis for any fine-tuned transformer,
generating:
  - SHAP summary bar chart (mean |SHAP| per token)
  - Waterfall / force plots for individual predictions
  - A helper function for use inside the Gradio demo

Usage:
    python src/explain.py --model distilbert --dataset kaggle --text "Obama announces new plan"
    python src/explain.py --model distilbert --dataset kaggle --n_samples 50
"""

import argparse
import logging
import warnings
import yaml
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # non-interactive backend for script use
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Optional

import torch
import shap
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore")


# ─── Helpers ─────────────────────────────────────────────────────────────────

def load_config(path: str = "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_pipeline(model_dir: str):
    """Load a HuggingFace text-classification pipeline from a fine-tuned checkpoint."""
    device = 0 if torch.cuda.is_available() else -1
    return pipeline(
        "text-classification",
        model=model_dir,
        tokenizer=model_dir,
        device=device,
        top_k=None,          # replaces deprecated return_all_scores=True in transformers 5.x
        truncation=True,
        max_length=128,
    )


# ─── SHAP Explainer ───────────────────────────────────────────────────────────

class FraudSpotterExplainer:
    """
    Wraps a HuggingFace pipeline with SHAP's Text explainer
    to produce token-level importance scores.
    """

    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        self.pipe      = load_pipeline(model_dir)
        self.explainer = shap.Explainer(self._predict_fn, shap.maskers.Text(r"\W+"))
        logger.info(f"SHAP explainer initialised for: {model_dir}")

    def _predict_fn(self, texts):
        """Adapter: returns probability array of shape (N, 2) for SHAP."""
        results = self.pipe(list(texts))
        # Normalise: top_k=None returns list-of-lists; guard against flat list of dicts
        if results and isinstance(results[0], dict):
            results = [results]  # single input — wrap to list-of-lists
        probs = np.array(
            [[r["score"] for r in sorted(res, key=lambda x: x["label"])] for res in results]
        )
        return probs

    def explain(self, text: str) -> shap.Explanation:
        """Return a SHAP Explanation object for a single text."""
        return self.explainer([text])

    def explain_batch(self, texts: list[str]) -> shap.Explanation:
        """Return SHAP Explanation objects for a batch of texts."""
        return self.explainer(texts)

    def _extract_token_values(self, sv_item, class_idx: int):
        """
        Extract (tokens, abs_shap_values) from a single SHAP Explanation item.
        Handles both old (values shape [n_tokens, n_classes]) and new (1-D per output) SHAP formats.
        """
        tokens = sv_item.data
        v = sv_item.values
        if v.ndim == 2:
            # shape (n_tokens, n_classes)
            vals = v[:, class_idx]
        elif v.ndim == 1:
            # shape (n_tokens,) — single-output explainer
            vals = v
        else:
            vals = v.flatten()
        return tokens, vals

    def plot_text_importance(
        self,
        text: str,
        save_path: Optional[Path] = None,
        class_idx: int = 1,
    ) -> plt.Figure:
        """
        Produce a horizontal SHAP bar chart for the tokens of a single input.

        Args:
            text:       Input headline / article snippet.
            save_path:  If provided, saves the figure to this path.
            class_idx:  1 for "REAL", 0 for "FAKE" SHAP values.

        Returns:
            matplotlib Figure object.
        """
        shap_values = self.explain(text)
        tokens, values = self._extract_token_values(shap_values[0], class_idx)

        # Sort by absolute value
        sorted_idx = np.argsort(np.abs(values))[::-1][:20]
        sorted_tokens = [tokens[i] for i in sorted_idx]
        sorted_values = values[sorted_idx]

        colors = ["#4361ee" if v > 0 else "#f72585" for v in sorted_values]

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.barh(range(len(sorted_tokens)), sorted_values, color=colors, edgecolor="none")
        ax.set_yticks(range(len(sorted_tokens)))
        ax.set_yticklabels(sorted_tokens, fontsize=10)
        ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_xlabel("SHAP value (impact on REAL probability)", fontsize=11)
        ax.set_title("Token-Level SHAP Feature Importance", fontsize=13, fontweight="bold")
        ax.invert_yaxis()
        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=150)
            logger.info(f"SHAP bar chart saved → {save_path}")

        return fig

    def summary_plot(
        self,
        texts: list[str],
        n_samples: int = 50,
        save_path: Optional[Path] = None,
        class_idx: int = 1,
    ) -> None:
        """
        Aggregate SHAP bar chart over a random sample of texts.
        Shows mean |SHAP| per unique token across all samples.
        """
        sample = texts[:n_samples]
        shap_values = self.explain_batch(sample)

        # Collect all (token, |shap|) pairs — handle ragged per-sample explanations
        all_tokens  = []
        all_absvals = []
        for i in range(len(sample)):
            tkns, vals = self._extract_token_values(shap_values[i], class_idx)
            all_tokens.extend(tkns)
            all_absvals.extend(np.abs(vals))

        df = pd.DataFrame({"token": all_tokens, "abs_shap": all_absvals})
        df = df.groupby("token")["abs_shap"].mean().sort_values(ascending=False).head(20)

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.barh(df.index[::-1], df.values[::-1], color="#4361ee", edgecolor="none")
        ax.set_xlabel("Mean |SHAP value|", fontsize=11)
        ax.set_title("Global Token Importance (Mean |SHAP|)", fontsize=13, fontweight="bold")
        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=150)
            logger.info(f"SHAP summary plot saved → {save_path}")
        else:
            plt.show()
        plt.close(fig)


# ─── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SHAP explainability for FraudSpotter")
    parser.add_argument("--model",     choices=["bert", "distilbert"], default="distilbert")
    parser.add_argument("--dataset",   choices=["kaggle", "liar"],     default="kaggle")
    parser.add_argument("--text",      type=str, default=None,
                        help="Single headline to explain (overrides --n_samples)")
    parser.add_argument("--n_samples", type=int, default=50,
                        help="Number of test samples for summary plot")
    parser.add_argument("--config",    default="config.yaml")
    args = parser.parse_args()

    cfg         = load_config(args.config)
    model_dir   = (
        Path(cfg["models"][args.model]["output_dir"]) / args.dataset / "best_model"
    )
    figures_dir = Path(cfg["outputs"]["figures_dir"]) / f"{args.model}_{args.dataset}"
    figures_dir.mkdir(parents=True, exist_ok=True)

    explainer = FraudSpotterExplainer(str(model_dir))

    if args.text:
        logger.info(f"Explaining: '{args.text}'")
        save_path = figures_dir / "shap_single.png"
        explainer.plot_text_importance(args.text, save_path=save_path)
    else:
        # Summary over test set sample
        test_csv = Path(cfg["data"]["processed_dir"]) / args.dataset / "test.csv"
        df_test  = pd.read_csv(test_csv)
        texts    = df_test["text"].tolist()
        save_path = figures_dir / "shap_summary.png"
        explainer.summary_plot(texts, n_samples=args.n_samples, save_path=save_path)
