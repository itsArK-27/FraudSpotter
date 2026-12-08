"""
FraudSpotter — Utility Functions
=================================
Shared helpers used across training, evaluation, and the Gradio demo.
"""

import os
import re
import logging
import yaml
import torch
import numpy as np
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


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

def get_hf_repo_id(cfg: dict, model_key: str, dataset: str) -> Optional[str]:
    """
    Resolve an optional Hugging Face Hub repo ID for the given model and dataset.

    Precedence:
      1. Env var ``FRAUDSPOTTER_HF_REPO_<MODEL>_<DATASET>``
         (e.g. ``FRAUDSPOTTER_HF_REPO_DISTILBERT_KAGGLE``)
      2. Config entry ``cfg["models"][model_key]["hf_repos"][dataset]``
      3. Env var ``HF_MODEL_NAMESPACE`` or ``cfg["models"]["hf_namespace"]``,
         producing ``<namespace>/fraudspotter-<model_key>-<dataset>``
    """
    env_specific = os.environ.get(
        f"FRAUDSPOTTER_HF_REPO_{model_key.upper()}_{dataset.upper()}", ""
    ).strip()
    if env_specific:
        return env_specific

    models_cfg = cfg.get("models", {})
    model_cfg = models_cfg.get(model_key, {})
    cfg_specific = model_cfg.get("hf_repos", {}).get(dataset, "")
    if isinstance(cfg_specific, str) and cfg_specific.strip():
        return cfg_specific.strip()

    namespace = (
        os.environ.get("HF_MODEL_NAMESPACE", "").strip()
        or str(models_cfg.get("hf_namespace", "")).strip()
    )
    if namespace:
        namespace = namespace.strip("/")
        return f"{namespace}/fraudspotter-{model_key}-{dataset}"

    return None


def resolve_model_dir(cfg: dict, model_key: str, dataset: str) -> Path:
    """
    Return the local Path to the best_model checkpoint for the given
    model_key ('bert' or 'distilbert') and dataset ('kaggle' or 'liar').

    Resolves relative `output_dir` paths against both the current working
    directory and the repository root so checkpoints are found regardless of
    where the server is launched from.

    If the local checkpoint directory does not exist, falls back to downloading
    and caching the model snapshot from Hugging Face Hub when
    ``HF_MODEL_NAMESPACE`` or ``FRAUDSPOTTER_HF_REPO_<MODEL>_<DATASET>`` is set.
    Raises FileNotFoundError if neither local nor HF Hub checkpoint is available.
    """
    raw_rel = Path(cfg["models"][model_key]["output_dir"]) / dataset / "best_model"
    project_root = Path(__file__).resolve().parent.parent
    candidates = [raw_rel]
    if not raw_rel.is_absolute():
        candidates.append(project_root / raw_rel)

    for candidate in candidates:
        if candidate.exists():
            return candidate

    path = candidates[-1]

    repo_id = get_hf_repo_id(cfg, model_key, dataset)
    if repo_id:
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise FileNotFoundError(
                f"Checkpoint not found locally at {path} and huggingface_hub is not installed "
                f"to fetch '{repo_id}'."
            ) from exc

        hf_token = os.environ.get("HF_TOKEN", "").strip() or None
        logger.info("Local checkpoint %s missing; fetching from HF Hub: %s", path, repo_id)
        try:
            cached_dir = snapshot_download(repo_id=repo_id, token=hf_token)
            return Path(cached_dir)
        except Exception as exc:
            raise FileNotFoundError(
                f"Checkpoint not found locally at {path} and failed to download "
                f"from Hugging Face Hub '{repo_id}': {exc}"
            ) from exc

    raise FileNotFoundError(
        f"Checkpoint not found: {path}\n"
        "Run train.py first to generate the model checkpoint, or configure "
        "HF_MODEL_NAMESPACE / FRAUDSPOTTER_HF_REPO_<MODEL>_<DATASET> for HF Hub fallback."
    )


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
