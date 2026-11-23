"""
FraudSpotter — Utility Functions
=================================
Shared helpers used across training, evaluation, and the Gradio demo.
"""

import re
import yaml
import torch
import numpy as np
from pathlib import Path


# ─── Config ───────────────────────────────────────────────────────────────────

def load_config(path: str = "config.yaml") -> dict:
    """Load and return the project config YAML."""
    with open(path) as f:
        return yaml.safe_load(f)


# ─── Text Preprocessing ──────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """Lightweight text normalisation (mirrors data_preprocessing.clean_text)."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"^[a-z\s,/]+\s*\((reuters|ap|afp|bloomberg|xinhua|upi|dpa)\)\s*[-–—:]?\s*", " ", text)
    text = re.sub(r"\b(reuters|afp)\b", " ", text)
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^a-z0-9\s'\-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ─── Device Detection ────────────────────────────────────────────────────────

def get_device() -> torch.device:
    """Return the best available device (CUDA → MPS → CPU)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ─── Model Resolution ────────────────────────────────────────────────────────

def resolve_model_dir(cfg: dict, model_key: str, dataset: str) -> Path:
    """
    Return the path to the best_model checkpoint for the given
    model_key ('bert' or 'distilbert') and dataset ('kaggle' or 'liar').
    Raises FileNotFoundError if the checkpoint does not exist.
    """
    path = Path(cfg["models"][model_key]["output_dir"]) / dataset / "best_model"
    if not path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}\n"
            "Run train.py first to generate the model checkpoint."
        )
    return path


# ─── Label Formatting ────────────────────────────────────────────────────────

LABEL_EMOJI = {
    "REAL": "✅",
    "FAKE": "🚨",
}

LABEL_COLOR = {
    "REAL": "#22c55e",
    "FAKE": "#ef4444",
}


def format_prediction(label: str, prob: float) -> str:
    """Return a formatted string for display in Gradio UI."""
    emoji = LABEL_EMOJI.get(label, "❓")
    color = LABEL_COLOR.get(label, "#888888")
    return f"{emoji} **{label}** (confidence: {prob * 100:.1f}%)"


# ─── Seed ─────────────────────────────────────────────────────────────────────

def set_seed(seed: int = 42) -> None:
    """Set global random seeds for reproducibility."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
