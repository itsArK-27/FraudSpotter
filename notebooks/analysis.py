"""
FraudSpotter — Complete Analysis Notebook
==========================================
Run this script to generate all analysis figures, evaluation results,
and model comparison tables in one shot (without Jupyter).

Alternatively, open in Jupyter:
    jupyter notebook notebooks/analysis.py   (using jupytext / percent format)

Steps:
  1. EDA — label distribution, text length distribution
  2. Training curve visualization (from HF trainer logs)
  3. Full model evaluation: confusion matrix + ROC curves
  4. SHAP summary plots
  5. Model comparison table export
"""

# %% [markdown]
# # FraudSpotter — Exploratory Analysis & Results

# %%
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from collections import Counter

plt.style.use("seaborn-v0_8-darkgrid")
plt.rcParams.update({
    "figure.facecolor": "#0f172a",
    "axes.facecolor":   "#1e293b",
    "axes.labelcolor":  "#94a3b8",
    "text.color":       "#f8fafc",
    "xtick.color":      "#94a3b8",
    "ytick.color":      "#94a3b8",
    "axes.edgecolor":   "#334155",
    "grid.color":       "#334155",
    "figure.dpi":       150,
})

ACCENT = ["#6366f1", "#f472b6", "#22c55e", "#f59e0b"]

with open("config.yaml") as f:
    CFG = yaml.safe_load(f)

FIGURES = Path(CFG["outputs"]["figures_dir"])
FIGURES.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## 1. Exploratory Data Analysis

# %%
def eda_for_dataset(name: str):
    base = Path(CFG["data"]["processed_dir"]) / name
    if not (base / "train.csv").exists():
        print(f"[SKIP] {name} not preprocessed yet.")
        return

    splits = {s: pd.read_csv(base / f"{s}.csv") for s in ["train", "val", "test"]}
    df_all = pd.concat(splits.values(), ignore_index=True)

    fig = plt.figure(figsize=(14, 5))
    fig.suptitle(f"EDA — {name.upper()} Dataset", fontsize=14, fontweight="bold", y=1.02)
    gs  = gridspec.GridSpec(1, 3, figure=fig)

    # Label distribution
    ax1 = fig.add_subplot(gs[0])
    counts = df_all["label"].value_counts()
    ax1.bar(["Fake", "Real"], [counts.get(0, 0), counts.get(1, 0)],
            color=[ACCENT[1], ACCENT[2]], edgecolor="none", width=0.55)
    ax1.set_title("Label Distribution", fontsize=11)
    ax1.set_ylabel("Count")
    for i, v in enumerate([counts.get(0, 0), counts.get(1, 0)]):
        ax1.text(i, v + 50, str(v), ha="center", fontsize=9)

    # Text length distribution
    ax2 = fig.add_subplot(gs[1])
    df_all["length"] = df_all["text"].str.split().str.len()
    for lbl, color in zip([0, 1], [ACCENT[1], ACCENT[2]]):
        subset = df_all[df_all["label"] == lbl]["length"]
        ax2.hist(subset, bins=40, alpha=0.65, color=color,
                 label=["Fake", "Real"][lbl], edgecolor="none")
    ax2.set_title("Text Length (words)", fontsize=11)
    ax2.set_xlabel("Word Count")
    ax2.legend()

    # Split sizes
    ax3 = fig.add_subplot(gs[2])
    split_names = list(splits.keys())
    split_sizes = [len(v) for v in splits.values()]
    ax3.bar(split_names, split_sizes, color=ACCENT[:3], edgecolor="none", width=0.5)
    ax3.set_title("Split Sizes", fontsize=11)
    ax3.set_ylabel("Samples")
    for i, v in enumerate(split_sizes):
        ax3.text(i, v + 20, str(v), ha="center", fontsize=9)

    plt.tight_layout()
    out = FIGURES / f"eda_{name}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.show()
    print(f"Saved: {out}")


eda_for_dataset("kaggle")
eda_for_dataset("liar")

# %% [markdown]
# ## 2. Model Evaluation

# %%
def run_evaluation():
    from src.evaluate import evaluate_model, compare_models
    print("Running model evaluation ...")
    compare_models(CFG)

run_evaluation()

# %% [markdown]
# ## 3. SHAP Summary Plots

# %%
def run_shap_summary(model_key: str = "distilbert", dataset: str = "kaggle", n: int = 50):
    from src.explain import FraudSpotterExplainer
    from src.utils import resolve_model_dir

    model_dir = resolve_model_dir(CFG, model_key, dataset)
    test_csv  = Path(CFG["data"]["processed_dir"]) / dataset / "test.csv"
    texts     = pd.read_csv(test_csv)["text"].tolist()

    explainer = FraudSpotterExplainer(str(model_dir))
    save_path = FIGURES / f"{model_key}_{dataset}" / "shap_summary.png"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    explainer.summary_plot(texts, n_samples=n, save_path=save_path)

run_shap_summary()

# %% [markdown]
# ## 4. Model Comparison Table

# %%
reports_dir = Path(CFG["outputs"]["reports_dir"])
cmp_file    = reports_dir / "model_comparison.csv"
if cmp_file.exists():
    df_cmp = pd.read_csv(cmp_file)
    print("\n=== Model Comparison ===")
    print(df_cmp.to_string(index=False))

    # Heatmap
    pivot_f1 = df_cmp.pivot(index="model", columns="dataset", values="f1")
    fig, ax  = plt.subplots(figsize=(6, 3))
    sns.heatmap(pivot_f1, annot=True, fmt=".4f", cmap="YlGnBu", ax=ax,
                linewidths=0.5, cbar_kws={"label": "F1 Score"})
    ax.set_title("F1 Score Comparison (BERT vs DistilBERT)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    out = FIGURES / "model_comparison_heatmap.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Saved: {out}")
else:
    print("model_comparison.csv not found — run evaluate.py --compare first.")
