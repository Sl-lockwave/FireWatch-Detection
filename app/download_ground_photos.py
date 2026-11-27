"""
Download the 1,000 ground-level photos analysed by the VLM, one by one,
for the "Example photo" and "Random photo" modes of the interface.

Source: Kaggle dataset kutaykutlu/forest-fire (the dataset used by the VLM).
Only the photos listed in vlm/outputs/vlm_predictions.csv are downloaded,
then prepared exactly like the VLM sample (RGB, 512 x 512, Lanczos, JPEG
quality 95) under the same file names, so that each photo matches its
precomputed VLM answer.

Result: vlm/data/analysed/<image_name>.jpg  (ignored by Git)

Usage (from the project root, resumable):
    python app/download_ground_photos.py
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import kagglehub
import pandas as pd
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "vlm" / "outputs" / "vlm_predictions.csv"
OUT_DIR = ROOT / "vlm" / "data" / "analysed"
DATASET = "kutaykutlu/forest-fire"
FOLDERS = ("train-smoke", "test_big", "train_fire")   # prefixes used in the CSV names
EXTENSIONS = (".jpg", ".png", ".jpeg", ".JPG", ".PNG")
IMG_SIZE = 512
WORKERS = 8                                         # parallel downloads


def kaggle_candidates(image_name: str) -> list[str]:
    """'test_big_000002.jpg' -> ['test_big/000002.jpg', 'test_big/000002.png', ...]"""
    stem = image_name.rsplit(".", 1)[0]
    for folder in FOLDERS:
        if stem.startswith(folder + "_"):
            original = stem[len(folder) + 1:]
            # train_fire images are mostly PNG: try that extension first
            exts = sorted(EXTENSIONS, key=lambda e: e.lower() != ".png") if folder == "train_fire" else EXTENSIONS
            return [f"{folder}/{original}{ext}" for ext in exts]
    raise ValueError(f"Unknown folder for {image_name}")


def download_one(image_name: str) -> bool:
    for kaggle_path in kaggle_candidates(image_name):
        try:
            local = kagglehub.dataset_download(DATASET, path=kaggle_path)
        except Exception:
            continue
        with Image.open(local) as img:
            img = img.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.Resampling.LANCZOS)
            img.save(OUT_DIR / image_name, "JPEG", quality=95)
        return True
    return False


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    names = pd.read_csv(CSV)["image_name"].tolist()
    todo = [n for n in names if not (OUT_DIR / n).exists()]
    print(f"{len(names)} photos listed, {len(names) - len(todo)} already here, {len(todo)} to download")

    with ThreadPoolExecutor(WORKERS) as pool:
        ok = list(tqdm(pool.map(download_one, todo), total=len(todo)))
    failed = [n for n, done in zip(todo, ok) if not done]
    print(f"Done: {len(names) - len(failed)} / {len(names)} photos in {OUT_DIR}")
    if failed:
        print(f"Not found on Kaggle ({len(failed)}):", ", ".join(failed[:10]))


if __name__ == "__main__":
    main()
