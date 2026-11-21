"""
Download the Wildfire Prediction Dataset (Satellite Images) from Kaggle
and copy it into data/{train,valid,test}/.

kagglehub downloads public datasets without needing kaggle.json.

Usage:
    python -m src.download_dataset
"""

import shutil
from pathlib import Path

import kagglehub

from src import config

DATASET_ID = "abdelghaniaaba/wildfire-prediction-dataset"


def main() -> None:
    # Download latest version (cached in ~/.cache/kagglehub)
    path = Path(kagglehub.dataset_download(DATASET_ID))
    print("Path to dataset files:", path)

    # Copy the three splits into data/
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    for split in ("train", "valid", "test"):
        source = next(path.rglob(split), None)
        if source is None or not source.is_dir():
            raise FileNotFoundError(f"Split '{split}' not found under {path}")
        target = config.DATA_DIR / split
        if target.exists():
            print(f"{target} already exists, skipping")
            continue
        shutil.copytree(source, target)
        print(f"Copied {split}/ -> {target}")


if __name__ == "__main__":
    main()
