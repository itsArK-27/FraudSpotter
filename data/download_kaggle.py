"""
FraudSpotter — Kaggle Dataset Download Helper
=============================================
Downloads the Kaggle Fake-and-Real News dataset automatically.
Requires a valid ~/.kaggle/kaggle.json or KAGGLE_USERNAME / KAGGLE_KEY env vars.

Usage:
    python data/download_kaggle.py
"""

import os
import sys
import zipfile
import logging
from pathlib import Path

# Load .env from project root so KAGGLE_USERNAME / KAGGLE_KEY are available
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
except ImportError:
    pass  # python-dotenv not installed; fall back to system env vars

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

DATASET_SLUG = "clmentbisaillon/fake-and-real-news-dataset"
OUTPUT_DIR   = Path("data/raw/kaggle")


def check_kaggle_credentials():
    """Verify that Kaggle API credentials are available."""
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if kaggle_json.exists():
        logger.info(f"Found Kaggle credentials at {kaggle_json}")
        return True
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        logger.info("Found KAGGLE_USERNAME / KAGGLE_KEY environment variables.")
        return True
    logger.error(
        "No Kaggle credentials found!\n"
        "Option 1: Place your kaggle.json in ~/.kaggle/kaggle.json\n"
        "Option 2: Set KAGGLE_USERNAME and KAGGLE_KEY environment variables.\n"
        "Get your token from: https://www.kaggle.com/settings/account"
    )
    return False


def download_dataset():
    try:
        import kaggle
    except ImportError:
        logger.error("kaggle package not installed. Run: pip install kaggle")
        sys.exit(1)

    if not check_kaggle_credentials():
        sys.exit(1)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    logger.info(f"Downloading dataset: {DATASET_SLUG}")
    kaggle.api.authenticate()
    kaggle.api.dataset_download_files(
        DATASET_SLUG,
        path=str(OUTPUT_DIR),
        unzip=True,
        quiet=False,
    )
    logger.info(f"Dataset downloaded and extracted to: {OUTPUT_DIR}")

    # Verify expected files
    expected = ["True.csv", "Fake.csv"]
    for fname in expected:
        fpath = OUTPUT_DIR / fname
        if fpath.exists():
            logger.info(f"  ✓ {fname} ({fpath.stat().st_size / 1e6:.1f} MB)")
        else:
            logger.warning(f"  ✗ {fname} not found — check the zip contents.")


if __name__ == "__main__":
    download_dataset()
