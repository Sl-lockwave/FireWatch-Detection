"""
Find and remove corrupted images from the Kaggle dataset.

A few files in the Wildfire Prediction Dataset are truncated and crash
PIL in the middle of training. This script opens every image and
deletes the ones that cannot be fully decoded.

Usage:
    python -m src.clean_dataset            # list corrupted files and delete them
    python -m src.clean_dataset --dry-run  # only list them
"""

import argparse
from pathlib import Path

from PIL import Image
from tqdm import tqdm

from src import config

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def is_corrupted(path: Path) -> bool:
    """Return True if the image cannot be fully decoded."""
    try:
        with Image.open(path) as img:
            img.verify()            # checks the file structure
        with Image.open(path) as img:
            img.convert("RGB").load()  # forces a full decode
        return False
    except Exception:
        return True


def find_corrupted(data_dir: Path) -> list[Path]:
    """Scan every image under data_dir and return the corrupted ones."""
    files = [p for p in data_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS]
    return [p for p in tqdm(files, desc="Checking images") if is_corrupted(p)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=config.DATA_DIR)
    parser.add_argument("--dry-run", action="store_true",
                        help="list corrupted files without deleting them")
    args = parser.parse_args()

    corrupted = find_corrupted(args.data_dir)
    print(f"\n{len(corrupted)} corrupted image(s) found.")
    for path in corrupted:
        print(f"  - {path}")
        if not args.dry_run:
            path.unlink()

    if corrupted and not args.dry_run:
        print("Corrupted images deleted.")


if __name__ == "__main__":
    main()
