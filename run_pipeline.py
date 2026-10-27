"""
FraudSpotter — Full Pipeline Runner
=====================================
One-shot script to run the entire pipeline end-to-end:
  1. Download data (Kaggle)
  2. Preprocess both datasets
  3. Fine-tune DistilBERT + BERT on Kaggle
  4. Fine-tune DistilBERT + BERT on LIAR
  5. Evaluate all models + generate comparison table
  6. Generate SHAP summary plots
  7. Launch Gradio demo

Usage:
    python run_pipeline.py
    python run_pipeline.py --skip-download      # if data already downloaded
    python run_pipeline.py --models distilbert  # train only DistilBERT
    python run_pipeline.py --datasets kaggle    # train only on Kaggle
    python run_pipeline.py --no-demo            # skip launching demo
"""

import argparse
import logging
import subprocess
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def run(cmd: list[str], step_name: str):
    logger.info(f"\n{'='*60}")
    logger.info(f"STEP: {step_name}")
    logger.info(f"CMD:  {' '.join(cmd)}")
    logger.info("="*60)
    result = subprocess.run(cmd, check=True)
    if result.returncode != 0:
        logger.error(f"Step failed: {step_name}")
        sys.exit(result.returncode)


def main():
    parser = argparse.ArgumentParser(description="FraudSpotter end-to-end pipeline")
    parser.add_argument("--skip-download", action="store_true",
                        help="Skip Kaggle data download (data already present)")
    parser.add_argument("--skip-train", action="store_true",
                        help="Skip training if best_model already exists for each model/dataset")
    parser.add_argument("--models",   nargs="+", choices=["bert", "distilbert"],
                        default=["bert", "distilbert"])
    parser.add_argument("--datasets", nargs="+", choices=["kaggle", "liar"],
                        default=["kaggle", "liar"])
    parser.add_argument("--no-demo",  action="store_true",
                        help="Do not launch the demo at the end")
    parser.add_argument("--ui",       choices=["react", "gradio"], default="react",
                        help="Choose interface to launch: 'react' (default, modern full-screen suite) or 'gradio'")
    parser.add_argument("--config",   default="config.yaml")
    args = parser.parse_args()

    py = sys.executable

    # ── 1. Download ──────────────────────────────────────
    if not args.skip_download:
        run([py, "data/download_kaggle.py"], "Download Kaggle Dataset")

    # ── 2. Preprocess ────────────────────────────────────
    run([py, "src/data_preprocessing.py"], "Preprocess All Datasets")

    # ── 3 & 4. Train ─────────────────────────────────────
    for model in args.models:
        for dataset in args.datasets:
            model_out = Path("models") / model / dataset / "best_model"
            if args.skip_train and model_out.exists():
                logger.info(f"Skipping training — best_model already exists: {model_out}")
                continue
            run(
                [py, "src/train.py", "--model", model, "--dataset", dataset, "--config", args.config],
                f"Train {model.upper()} on {dataset.upper()}"
            )

    # ── 5. Evaluate ───────────────────────────────────────
    for model in args.models:
        for dataset in args.datasets:
            run(
                [py, "src/evaluate.py", "--model", model, "--dataset", dataset, "--config", args.config],
                f"Evaluate {model.upper()} on {dataset.upper()}"
            )
    run([py, "src/evaluate.py", "--compare", "--config", args.config], "Model Comparison Table")

    # ── 6. SHAP ───────────────────────────────────────────
    for model in args.models:
        for dataset in args.datasets:
            run(
                [py, "src/explain.py", "--model", model, "--dataset", dataset,
                 "--n_samples", "20", "--config", args.config],
                f"SHAP Summary — {model.upper()} / {dataset.upper()}"
            )

    # ── 7. Demo ───────────────────────────────────────────
    if not args.no_demo:
        if args.ui == "react":
            run([py, "app/api_server.py"], "Launch FraudSpotter React Suite")
        else:
            run([py, "app/demo.py", "--config", args.config], "Launch Gradio Demo")


if __name__ == "__main__":
    main()
