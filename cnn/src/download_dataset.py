"""
Download the California Sentinel-2 Active-Fire dataset (Zenodo, CC BY 4.0)
and organise it into fire / no-fire folders for classification.

Source: https://zenodo.org/records/22713948
    2,148 Sentinel-2 chips (512 x 512 px, 20 m), 25 California wildfires,
    false colour R = B12 (SWIR2), G = B11 (SWIR1), B = B8A (NIR),
    one mask per chip: 0 = background, 1 = active fire, 255 = no data.

The official split is kept: it holds out whole fires (18 train / 3 validation
/ 4 test), so test fires are never seen during training.

Labels and cleaning (every decision is written to results/dataset_cleaning.csv):
    - The masks are automatic (a SWIR threshold rule). An analyst re-labelled
      233 test chips by hand: the rule is confirmed for 95 % of chips with
      >= 100 fire pixels, but only 38 % of chips with fewer than 10 fire pixels
      (the others are bright clouds / smoke / reflections).
    - "wildfire"   : at least MIN_FIRE_PX (10) active-fire pixels
    - "nowildfire" : no active-fire pixel
    - 1 to 9 fire pixels: uncertain, removed (cannot be trusted as fire or no fire)
    - Test chips reviewed by the analyst use the analyst label instead.

Result:
    data/train/{wildfire,nowildfire}/*.png
    data/valid/{wildfire,nowildfire}/*.png
    data/test/{wildfire,nowildfire}/*.png

Usage:
    python -m src.download_dataset             # download (937 MB) + prepare
    python -m src.download_dataset --no-download  # zip already in data/_download/
"""

import argparse
import csv
import hashlib
import shutil
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from src import config

URL = ("https://zenodo.org/records/22713948/files/"
       "California_S2_Active_Fire_Dataset_v1.0.zip?download=1")
MD5 = "926dc2793370965ac5a7799bdf25629e"
DOWNLOAD_DIR = config.DATA_DIR / "_download"
ZIP_PATH = DOWNLOAD_DIR / "California_S2_Active_Fire_Dataset_v1.0.zip"
EXTRACT_DIR = DOWNLOAD_DIR / "extracted"
SPLIT_NAMES = {"train": "train", "val": "valid", "test": "test"}
MIN_FIRE_PX = 10              # below this, the automatic fire label is unreliable
CLEANING_LOG = config.RESULTS_DIR / "dataset_cleaning.csv"


def md5sum(path: Path) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download() -> None:
    """Download the zip (if missing) and check its md5."""
    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
    if not ZIP_PATH.exists():
        print(f"Downloading {URL} (937 MB) ...")
        urllib.request.urlretrieve(URL, ZIP_PATH)
    if md5sum(ZIP_PATH) != MD5:
        raise ValueError(f"md5 mismatch for {ZIP_PATH}: delete it and download again")
    print("Zip OK (md5 checked)")


def analyst_labels(root: Path) -> dict:
    """Return {file_name: True/False} for the test chips re-labelled by hand."""
    labels = {}
    for path in (root / "analyst_review" / "hand_masks").glob("*.png"):
        mask = np.asarray(Image.open(path))
        labels[path.name] = bool((mask == 1).any())
    return labels


def decide(fire_px: int, analyst: bool | None) -> tuple[str | None, str]:
    """Final label of one chip (None = removed) and the reason."""
    if analyst is not None:
        return ("wildfire" if analyst else "nowildfire"), "analyst label"
    if fire_px == 0:
        return "nowildfire", "no fire pixel"
    if fire_px >= MIN_FIRE_PX:
        return "wildfire", f">= {MIN_FIRE_PX} fire pixels"
    return None, f"removed: only {fire_px} fire pixel(s), unreliable"


def prepare() -> None:
    """Extract the zip, clean the labels and copy each chip into data/<split>/<class>/."""
    if not EXTRACT_DIR.exists():
        print("Extracting ...")
        with zipfile.ZipFile(ZIP_PATH) as z:
            z.extractall(EXTRACT_DIR)
    root = next(EXTRACT_DIR.iterdir())     # California_S2_Active_Fire_Dataset_v1.0/

    with open(root / "partitions.csv", newline="") as f:
        split_of_fire = {row["fire"]: SPLIT_NAMES[row["split"]] for row in csv.DictReader(f)}
    hand = analyst_labels(root)

    counts, log = {}, []
    with open(root / "summary.csv", newline="") as f:
        for row in csv.DictReader(f):
            split = split_of_fire[row["fire"]]
            fire_px = int(row["fire_px"])
            analyst = hand.get(row["file_name"]) if split == "test" else None
            label, reason = decide(fire_px, analyst)
            log.append({"file_name": row["file_name"], "fire": row["fire"], "split": split,
                        "fire_px": fire_px,
                        "analyst": "" if analyst is None else ("fire" if analyst else "no fire"),
                        "label": label or "removed", "reason": reason})
            counts[(split, label or "removed")] = counts.get((split, label or "removed"), 0) + 1
            if label is None:
                continue
            target = config.DATA_DIR / split / label
            target.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root / "images" / row["file_name"], target / row["file_name"])

    config.ensure_dirs()
    with open(CLEANING_LOG, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(log[0]))
        writer.writeheader()
        writer.writerows(log)

    for split in ("train", "valid", "test"):
        print(f"{split:5s}: {counts.get((split, 'wildfire'), 0):4d} wildfire | "
              f"{counts.get((split, 'nowildfire'), 0):4d} nowildfire | "
              f"{counts.get((split, 'removed'), 0):3d} removed")
    changed = sum(1 for r in log if r["reason"] == "analyst label"
                  and (r["analyst"] == "fire") != (r["fire_px"] > 0))
    print(f"Test labels corrected by the analyst review: {changed}")
    print(f"Cleaning log: {CLEANING_LOG}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-download", action="store_true",
                        help="use the zip already in data/_download/")
    args = parser.parse_args()

    for split in ("train", "valid", "test"):
        if (config.DATA_DIR / split).exists():
            raise FileExistsError(f"{config.DATA_DIR / split} already exists: delete it first")

    if not args.no_download:
        download()
    elif not ZIP_PATH.exists():
        raise FileNotFoundError(f"{ZIP_PATH} not found")
    prepare()


if __name__ == "__main__":
    main()
