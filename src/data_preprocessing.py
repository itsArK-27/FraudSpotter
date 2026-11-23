"""
FraudSpotter — Data Preprocessing Pipeline
==========================================
Handles loading, cleaning, and splitting data from:
  1. Kaggle Fake News Detection Dataset
  2. LIAR Dataset (HuggingFace hub)
"""

import os
import re
import logging
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Optional
from sklearn.model_selection import train_test_split
from datasets import load_dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ─── Text Cleaning ────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """
    Basic text normalization:
      - Lowercase
      - Strip news agency wire/dateline patterns (removes wire leakage)
      - Remove URLs, HTML tags, special characters
      - Collapse whitespace
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"^[a-z\s,/]+\s*\((reuters|ap|afp|bloomberg|xinhua|upi|dpa)\)\s*[-–—:]?\s*", " ", text)
    text = re.sub(r"\b(reuters|afp)\b", " ", text)
    text = re.sub(r"http\S+|www\S+", " ", text)           # URLs
    text = re.sub(r"<[^>]+>", " ", text)                   # HTML tags
    text = re.sub(r"[^a-z0-9\s\'\-]", " ", text)           # special chars
    text = re.sub(r"\s+", " ", text).strip()                # collapse spaces
    return text


# ─── Kaggle Dataset ───────────────────────────────────────────────────────────

def load_kaggle_dataset(raw_dir: str) -> pd.DataFrame:
    """
    Load the Kaggle Fake-and-Real News dataset.

    Expects the following CSVs to be present in `raw_dir/kaggle/`:
      - True.csv   (label=1)
      - Fake.csv   (label=0)

    To download automatically:
        kaggle datasets download -d clmentbisaillon/fake-and-real-news-dataset
    """
    kaggle_dir = Path(raw_dir) / "kaggle"
    true_path = kaggle_dir / "True.csv"
    fake_path = kaggle_dir / "Fake.csv"

    if not true_path.exists() or not fake_path.exists():
        raise FileNotFoundError(
            f"Kaggle CSVs not found in {kaggle_dir}.\n"
            "Run: kaggle datasets download -d clmentbisaillon/fake-and-real-news-dataset\n"
            "then unzip into data/raw/kaggle/"
        )

    logger.info("Loading Kaggle True.csv ...")
    df_true = pd.read_csv(true_path)
    df_true["label"] = 1

    logger.info("Loading Kaggle Fake.csv ...")
    df_fake = pd.read_csv(fake_path)
    df_fake["label"] = 0

    df = pd.concat([df_true, df_fake], ignore_index=True)

    # Use title (headline) only for classification to prevent Reuters dateline leak
    df["text"] = df["title"].fillna("")
    df = df[["text", "label"]].dropna()
    logger.info(f"Kaggle dataset: {len(df)} samples | Real={df.label.sum()} | Fake={(df.label==0).sum()}")
    return df


# ─── LIAR Dataset ─────────────────────────────────────────────────────────────

# LIAR has 6 labels; binarise into real vs fake
LIAR_LABEL_MAP = {
    "true": 1,
    "mostly-true": 1,
    "half-true": 1,
    "barely-true": 0,
    "false": 0,
    "pants-fire": 0,
}

# Column names for the LIAR TSV files (no header row)
LIAR_COLUMNS = [
    "id", "label", "statement", "subject", "speaker", "job_title",
    "state_info", "party_affiliation", "barely_true_cnt", "false_cnt",
    "half_true_cnt", "mostly_true_cnt", "pants_fire_cnt", "context",
]

LIAR_ZIP_URL = "https://www.cs.ucsb.edu/~william/data/liar_dataset.zip"

# Map zip-internal filenames → our split names
LIAR_SPLIT_FILES = {
    "train":      "train.tsv",
    "validation": "valid.tsv",
    "test":       "test.tsv",
}


def load_liar_dataset(cache_dir: str = "data/raw/liar") -> pd.DataFrame:
    """
    Download the official LIAR dataset zip from UCSB, extract TSV files,
    and binarise labels. Falls back to cached copies if already downloaded.
    Returns a DataFrame with columns ['text', 'label'].
    """
    import urllib.request
    import zipfile

    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)

    zip_path = cache / "liar_dataset.zip"
    if not zip_path.exists():
        logger.info(f"Downloading LIAR dataset from {LIAR_ZIP_URL} ...")
        urllib.request.urlretrieve(LIAR_ZIP_URL, zip_path)
        logger.info("Download complete.")

    # Extract if TSV files are missing
    if not (cache / "train.tsv").exists():
        logger.info("Extracting LIAR zip ...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(cache)

    rows = []
    for split, fname in LIAR_SPLIT_FILES.items():
        fpath = cache / fname
        if not fpath.exists():
            logger.warning(f"Expected {fpath} after extraction — skipping {split} split.")
            continue
        logger.info(f"Loading LIAR {split} split from {fpath} ...")
        df_split = pd.read_csv(fpath, sep="\t", header=None, names=LIAR_COLUMNS)
        for _, row in df_split.iterrows():
            label_str = str(row["label"]).strip()
            binary_label = LIAR_LABEL_MAP.get(label_str, -1)
            if binary_label == -1:
                continue
            rows.append({"text": str(row["statement"]), "label": binary_label})

    df = pd.DataFrame(rows)
    logger.info(f"LIAR dataset: {len(df)} samples | Real={df.label.sum()} | Fake={(df.label==0).sum()}")
    return df


# ─── Preprocessing & Splitting ────────────────────────────────────────────────

def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Clean text column and drop empty rows."""
    df = df.copy()
    df["text"] = df["text"].apply(clean_text)
    df = df[df["text"].str.len() > 10].reset_index(drop=True)
    return df


def split_dataset(
    df: pd.DataFrame,
    test_size: float = 0.15,
    val_size: float = 0.15,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified train / validation / test split."""
    train_val, test = train_test_split(
        df, test_size=test_size, stratify=df["label"], random_state=seed
    )
    relative_val = val_size / (1 - test_size)
    train, val = train_test_split(
        train_val, test_size=relative_val, stratify=train_val["label"], random_state=seed
    )
    logger.info(f"Split → Train: {len(train)} | Val: {len(val)} | Test: {len(test)}")
    return train, val, test


# ─── Save / Load Utilities ────────────────────────────────────────────────────

def save_splits(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    processed_dir: str,
    prefix: str = "kaggle",
) -> None:
    """Save processed splits as CSV files."""
    out = Path(processed_dir) / prefix
    out.mkdir(parents=True, exist_ok=True)
    train.to_csv(out / "train.csv", index=False)
    val.to_csv(out / "val.csv", index=False)
    test.to_csv(out / "test.csv", index=False)
    logger.info(f"Saved splits to {out}")


def load_splits(processed_dir: str, prefix: str = "kaggle") -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load pre-saved CSV splits."""
    base = Path(processed_dir) / prefix
    train = pd.read_csv(base / "train.csv")
    val   = pd.read_csv(base / "val.csv")
    test  = pd.read_csv(base / "test.csv")
    return train, val, test


# ─── Main Pipeline Entry Point ────────────────────────────────────────────────

if __name__ == "__main__":
    import yaml

    with open("config.yaml") as f:
        cfg = yaml.safe_load(f)["data"]

    raw_dir       = cfg["raw_dir"]
    processed_dir = cfg["processed_dir"]
    test_size     = cfg["test_size"]
    val_size      = cfg["val_size"]
    seed          = cfg["seed"]

    # ── Kaggle ────────────────────────────
    logger.info("=== Processing Kaggle Dataset ===")
    df_kaggle = load_kaggle_dataset(raw_dir)
    df_kaggle = preprocess(df_kaggle)
    train_k, val_k, test_k = split_dataset(df_kaggle, test_size, val_size, seed)
    save_splits(train_k, val_k, test_k, processed_dir, prefix="kaggle")

    # ── LIAR ──────────────────────────────
    logger.info("=== Processing LIAR Dataset ===")
    df_liar = load_liar_dataset()
    df_liar = preprocess(df_liar)
    train_l, val_l, test_l = split_dataset(df_liar, test_size, val_size, seed)
    save_splits(train_l, val_l, test_l, processed_dir, prefix="liar")

    logger.info("Data preprocessing complete.")
