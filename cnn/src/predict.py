"""
Run inference on one satellite image. This is the public API of the CNN module.

Input  : a satellite image
Output : fire or no fire

Python:
    from src.predict import detect_fire
    result = detect_fire("tile.jpg")
    result["label"]             # "wildfire" | "nowildfire"
    result["fire_probability"]  # float in [0, 1]

Command line:
    python -m src.predict --image path/to/tile.jpg
"""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image

from src import config
from src.dataset import get_eval_transform
from src.model import load_checkpoint

# The model is loaded once and reused across calls
_cache: dict = {}


def _get_model(weights: Path):
    key = str(Path(weights).resolve())
    if key not in _cache:
        _cache[key] = load_checkpoint(weights)
    return _cache[key]


def detect_fire(image_path: str | Path,
                weights: str | Path = config.BEST_MODEL_PATH,
                threshold: float = config.FIRE_THRESHOLD) -> dict:
    """
    Classify one satellite image as fire or no fire.

    image_path : path to an RGB satellite image
    weights    : checkpoint produced by train.py
    threshold  : decision threshold on P(fire)
    """
    model, ckpt = _get_model(Path(weights))
    image = Image.open(image_path).convert("RGB")
    tensor = get_eval_transform(ckpt["img_size"])(image).unsqueeze(0).to(config.DEVICE)

    with torch.no_grad():
        prob = torch.sigmoid(model(tensor)).item()

    return {
        "label": config.CLASS_NAMES[int(prob >= threshold)],
        "fire_probability": round(prob, 4),   # e.g. 0.9807 = 98.07 %
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=config.BEST_MODEL_PATH)
    parser.add_argument("--threshold", type=float, default=config.FIRE_THRESHOLD)
    args = parser.parse_args()

    result = detect_fire(args.image, args.weights, args.threshold)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
