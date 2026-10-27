"""
FraudSpotter — Transformer Fine-Tuning Pipeline
================================================
Fine-tunes BERT and DistilBERT for binary fake-news classification.
Supports HuggingFace Trainer API with full logging, checkpointing,
and class-weight balancing.

Usage:
    python src/train.py --model bert     --dataset kaggle
    python src/train.py --model distilbert --dataset kaggle
    python src/train.py --model distilbert --dataset liar
"""

import argparse
import logging
import os
import yaml
import numpy as np
import pandas as pd
from pathlib import Path

import torch
from torch import nn
from datasets import Dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
)
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ─── Helpers ─────────────────────────────────────────────────────────────────

def load_config(path: str = "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_csv_splits(processed_dir: str, dataset: str) -> DatasetDict:
    base = Path(processed_dir) / dataset
    splits = {}
    for split in ["train", "val", "test"]:
        df = pd.read_csv(base / f"{split}.csv")
        splits[split] = Dataset.from_pandas(df[["text", "label"]])
    return DatasetDict(splits)


# ─── Tokenisation ────────────────────────────────────────────────────────────

def make_tokenise_fn(tokenizer, max_length: int):
    def tokenise(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_length,
            padding=False,           # dynamic padding via DataCollator
        )
    return tokenise


# ─── Metrics ─────────────────────────────────────────────────────────────────

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return {
        "accuracy":  accuracy_score(labels, predictions),
        "f1":        f1_score(labels, predictions, average="binary"),
        "precision": precision_score(labels, predictions, average="binary", zero_division=0),
        "recall":    recall_score(labels, predictions, average="binary", zero_division=0),
    }


# ─── Class-Weighted Trainer ──────────────────────────────────────────────────

class WeightedLossTrainer(Trainer):
    """Trainer subclass that applies class-weights to the cross-entropy loss."""

    def __init__(self, class_weights: torch.Tensor, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        loss_fn = nn.CrossEntropyLoss(
            weight=self.class_weights.to(logits.device)
        )
        loss = loss_fn(logits, labels)
        return (loss, outputs) if return_outputs else loss


# ─── Training Function ────────────────────────────────────────────────────────

def train(model_key: str, dataset_name: str, cfg: dict):
    """
    Full fine-tuning pipeline for a given model and dataset.

    Args:
        model_key:    "bert" or "distilbert"
        dataset_name: "kaggle" or "liar"
        cfg:          Loaded config dict
    """
    data_cfg     = cfg["data"]
    model_cfg    = cfg["models"][model_key]
    train_cfg    = cfg["training"]
    outputs_cfg  = cfg["outputs"]

    model_name   = model_cfg["name"]
    output_dir   = Path(model_cfg["output_dir"]) / dataset_name
    output_dir.mkdir(parents=True, exist_ok=True)
    results_dir  = Path(outputs_cfg["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"=== Training {model_name} on {dataset_name} ===")

    # ── Load Data ──────────────────────────────
    raw_ds = load_csv_splits(data_cfg["processed_dir"], dataset_name)

    # ── Tokeniser ─────────────────────────────
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenise_fn = make_tokenise_fn(tokenizer, max_length=data_cfg["max_length"])
    tokenised_ds = raw_ds.map(tokenise_fn, batched=True, remove_columns=["text"])
    tokenised_ds = tokenised_ds.rename_column("label", "labels")
    tokenised_ds.set_format("torch")

    # ── Class Weights ──────────────────────────
    train_labels = raw_ds["train"]["label"]
    classes = np.unique(train_labels)
    weights = compute_class_weight("balanced", classes=classes, y=train_labels)
    class_weights = torch.tensor(weights, dtype=torch.float)
    logger.info(f"Class weights: {dict(zip(classes, weights.round(3)))}")

    # ── Model ──────────────────────────────────
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,
        id2label={0: "FAKE", 1: "REAL"},
        label2id={"FAKE": 0, "REAL": 1},
    )

    # ── Training Arguments ─────────────────────
    # Compute warmup_steps from ratio (warmup_ratio removed in transformers 5.x)
    steps_per_epoch = len(tokenised_ds["train"]) // (
        train_cfg["batch_size"] * train_cfg["gradient_accumulation_steps"]
    )
    warmup_steps = int(train_cfg["warmup_ratio"] * steps_per_epoch * train_cfg["epochs"])

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=train_cfg["epochs"],
        per_device_train_batch_size=train_cfg["batch_size"],
        per_device_eval_batch_size=train_cfg["eval_batch_size"],
        learning_rate=train_cfg["learning_rate"],
        weight_decay=train_cfg["weight_decay"],
        warmup_steps=warmup_steps,
        fp16=train_cfg["fp16"] and torch.cuda.is_available(),
        gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
        eval_strategy="epoch",       # renamed from evaluation_strategy in transformers 5.x
        save_strategy="epoch",
        save_total_limit=train_cfg["save_total_limit"],
        load_best_model_at_end=train_cfg["load_best_model_at_end"],
        metric_for_best_model=train_cfg["metric_for_best_model"],
        greater_is_better=True,
        logging_steps=50,
        report_to="none",           # set "tensorboard" if desired
        seed=data_cfg["seed"],
    )

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # ── Trainer ────────────────────────────────
    trainer = WeightedLossTrainer(
        class_weights=class_weights,
        model=model,
        args=training_args,
        train_dataset=tokenised_ds["train"],
        eval_dataset=tokenised_ds["val"],
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    trainer.train()

    # ── Evaluate on Test Set ───────────────────
    logger.info("Evaluating on test set ...")
    test_results = trainer.evaluate(tokenised_ds["test"])
    logger.info(f"Test results: {test_results}")

    # Save results
    result_file = results_dir / f"{model_key}_{dataset_name}_results.yaml"
    with open(result_file, "w") as f:
        yaml.dump({"model": model_name, "dataset": dataset_name, **test_results}, f)

    # Save model & tokenizer
    best_model_dir = output_dir / "best_model"
    trainer.save_model(str(best_model_dir))
    tokenizer.save_pretrained(str(best_model_dir))
    logger.info(f"Best model saved to {best_model_dir}")

    return test_results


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
