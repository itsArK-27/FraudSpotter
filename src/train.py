"""
FraudSpotter — Transformer Fine-Tuning Pipeline
================================================
Fine-tunes BERT and DistilBERT for binary fake-news classification.
Native PyTorch pipeline optimized for Windows CUDA execution with bounded memory.

Usage:
    python src/train.py --model distilbert --dataset kaggle
    python src/train.py --model bert       --dataset kaggle
    python src/train.py --model distilbert --dataset liar
"""

import os
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import argparse
import logging
import time
import yaml
import numpy as np
import pandas as pd
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ─── Helpers ─────────────────────────────────────────────────────────────────

def load_config(path: str = "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_csv_splits(processed_dir: str, dataset: str) -> dict:
    base = Path(processed_dir) / dataset
    splits = {}
    for split in ["train", "val", "test"]:
        df = pd.read_csv(base / f"{split}.csv")
        splits[split] = {
            "text": df["text"].astype(str).tolist(),
            "label": df["label"].astype(int).tolist(),
        }
    return splits


def make_data_loader(split_data: dict, tokenizer, max_length: int, batch_size: int, shuffle: bool = False):
    enc = tokenizer(
        split_data["text"],
        truncation=True,
        max_length=max_length,
        padding=True,
        return_tensors="pt",
    )
    dataset = TensorDataset(
        enc["input_ids"],
        enc["attention_mask"],
        torch.tensor(split_data["label"], dtype=torch.long),
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def evaluate_loader(model, loader, device):
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for b_ids, b_mask, b_labels in loader:
            b_ids = b_ids.to(device)
            b_mask = b_mask.to(device)
            b_labels = b_labels.to(device)

            out = model(input_ids=b_ids, attention_mask=b_mask, labels=b_labels)
            total_loss += out.loss.item() * len(b_labels)

            preds = torch.argmax(out.logits, dim=-1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(b_labels.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    metrics = {
        "loss": float(total_loss / max(1, len(all_labels))),
        "accuracy": float(accuracy_score(all_labels, all_preds)),
        "f1": float(f1_score(all_labels, all_preds, average="binary")),
        "precision": float(precision_score(all_labels, all_preds, average="binary", zero_division=0)),
        "recall": float(recall_score(all_labels, all_preds, average="binary", zero_division=0)),
    }
    return metrics


# ─── Training Function ────────────────────────────────────────────────────────

def train(model_key: str, dataset_name: str, cfg: dict):
    data_cfg = cfg["data"]
    model_cfg = cfg["models"][model_key]
    train_cfg = cfg["training"]
    outputs_cfg = cfg["outputs"]

    model_name = model_cfg["name"]
    output_dir = Path(model_cfg["output_dir"]) / dataset_name
    output_dir.mkdir(parents=True, exist_ok=True)
    results_dir = Path(outputs_cfg["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"=== Training {model_name} on {dataset_name} using device: {device} ===")

    # ── Load Data ──────────────────────────────
    splits = load_csv_splits(data_cfg["processed_dir"], dataset_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    max_length = data_cfg.get("max_length", 64)
    batch_size = train_cfg.get("batch_size", 16)
    eval_batch_size = train_cfg.get("eval_batch_size", 32)

    logger.info(f"Building DataLoaders (Train: {len(splits['train']['label'])}, Val: {len(splits['val']['label'])}, Test: {len(splits['test']['label'])})...")
    train_loader = make_data_loader(splits["train"], tokenizer, max_length, batch_size=batch_size, shuffle=True)
    val_loader = make_data_loader(splits["val"], tokenizer, max_length, batch_size=eval_batch_size, shuffle=False)
    test_loader = make_data_loader(splits["test"], tokenizer, max_length, batch_size=eval_batch_size, shuffle=False)

    # ── Model ──────────────────────────────────
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,
        id2label={0: "FAKE", 1: "REAL"},
        label2id={"FAKE": 0, "REAL": 1},
    ).to(device)

    # ── Optimizer & Scheduler ──────────────────
    decay_params = [p for n, p in model.named_parameters() if not any(nd in n for nd in ["bias", "LayerNorm.weight"]) and p.requires_grad]
    no_decay_params = [p for n, p in model.named_parameters() if any(nd in n for nd in ["bias", "LayerNorm.weight"]) and p.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": train_cfg.get("weight_decay", 0.01)},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=float(train_cfg.get("learning_rate", 2e-5)),
        foreach=False,
    )

    epochs = train_cfg.get("epochs", 2)
    total_steps = len(train_loader) * epochs
    warmup_steps = int(train_cfg.get("warmup_ratio", 0.1) * total_steps)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)

    best_val_f1 = -1.0
    best_model_dir = output_dir / "best_model"

    # ── Training Loop ──────────────────────────
    logger.info(f"Starting training: {epochs} epochs, {len(train_loader)} batches/epoch, total {total_steps} steps")

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        t0 = time.time()

        for step, (b_ids, b_mask, b_labels) in enumerate(train_loader):
            b_ids = b_ids.to(device)
            b_mask = b_mask.to(device)
            b_labels = b_labels.to(device)

            optimizer.zero_grad(set_to_none=True)
            out = model(input_ids=b_ids, attention_mask=b_mask, labels=b_labels)
            loss = out.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()
            if (step + 1) % 250 == 0 or (step + 1) == len(train_loader):
                avg_loss = total_loss / (step + 1)
                logger.info(f"Epoch {epoch+1}/{epochs} | Step {step+1}/{len(train_loader)} | Batch Loss: {loss.item():.4f} | Avg Loss: {avg_loss:.4f}")

        elapsed = time.time() - t0
        logger.info(f"Epoch {epoch+1} finished in {elapsed:.1f}s. Evaluating on validation set...")

        val_metrics = evaluate_loader(model, val_loader, device)
        logger.info(
            f"Epoch {epoch+1} Val -> Accuracy: {val_metrics['accuracy']:.4f} | F1: {val_metrics['f1']:.4f} | "
            f"Precision: {val_metrics['precision']:.4f} | Recall: {val_metrics['recall']:.4f} | Loss: {val_metrics['loss']:.4f}"
        )

        if val_metrics["f1"] > best_val_f1:
            best_val_f1 = val_metrics["f1"]
            logger.info(f">> New best model saved to {best_model_dir} (Val F1: {best_val_f1:.4f})")
            model.save_pretrained(str(best_model_dir))
            tokenizer.save_pretrained(str(best_model_dir))

    # ── Evaluate on Test Set ───────────────────
    logger.info(f"Loading best checkpoint from {best_model_dir} for test evaluation...")
    best_model = AutoModelForSequenceClassification.from_pretrained(str(best_model_dir)).to(device)
    test_metrics = evaluate_loader(best_model, test_loader, device)
    logger.info(f"=== Final Test Results ===\n{test_metrics}")

    result_file = results_dir / f"{model_key}_{dataset_name}_results.yaml"
    with open(result_file, "w") as f:
        yaml.dump({"model": model_name, "dataset": dataset_name, **test_metrics}, f)
    logger.info(f"Saved test results to {result_file}")

    return test_metrics


# ─── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train FraudSpotter transformer model")
    parser.add_argument("--model",   choices=["bert", "distilbert"], default="distilbert",
                        help="Model architecture to fine-tune")
    parser.add_argument("--dataset", choices=["kaggle", "liar"], default="kaggle",
                        help="Dataset to train on")
    parser.add_argument("--config",  default="config.yaml", help="Path to config YAML")
    args = parser.parse_args()

    cfg = load_config(args.config)
    train(args.model, args.dataset, cfg)
