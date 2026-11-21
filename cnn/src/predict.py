"""
Run inference on one satellite image. This is the public API of the CNN module.

Python (used by the LSTM and Decision Tree modules):
    from src.predict import detect_fire
    result = detect_fire("tile.jpg", grid_size=64)
    result["fire_probability"]  # float in [0, 1]   -> Decision Tree input
    result["label"]             # "wildfire" | "nowildfire"
    result["fire_mask"]         # np.ndarray (H, W) uint8, 1 = burning -> LSTM initial grid
    result["heatmap"]           # np.ndarray (H, W) float in [0, 1]

Command line:
    python -m src.predict --image path/to/tile.jpg --gradcam
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from src import config
from src.dataset import get_eval_transform
from src.gradcam import compute_gradcam, heatmap_to_mask, overlay_heatmap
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
                with_gradcam: bool = True,
                grid_size: int | None = None,
                threshold: float = config.FIRE_THRESHOLD) -> dict:
    """
    Detect and localise a fire in one image.

    image_path   : path to an RGB satellite image
    weights      : checkpoint produced by train.py
    with_gradcam : also compute the heatmap and the fire mask
    grid_size    : if given, the mask is resized to (grid_size, grid_size)
                   to match the LSTM spread grid; otherwise it keeps
                   the original image size
    threshold    : decision threshold on P(fire)
    """
    model, ckpt = _get_model(Path(weights))
    image = Image.open(image_path).convert("RGB")
    tensor = get_eval_transform(ckpt["img_size"])(image).unsqueeze(0).to(config.DEVICE)

    with torch.no_grad():
        prob = torch.sigmoid(model(tensor)).item()
    is_fire = prob >= threshold

    result = {
        "fire_probability": round(prob, 4),
        "label": config.CLASS_NAMES[int(is_fire)],
    }

    if with_gradcam:
        heatmap = compute_gradcam(model, ckpt["model_name"], tensor)
        out_size = (grid_size, grid_size) if grid_size else image.size
        # No fire detected -> empty mask, so the LSTM does not start a fake fire
        mask = (heatmap_to_mask(heatmap, out_size) if is_fire
                else np.zeros((out_size[1], out_size[0]), dtype=np.uint8))
        result["heatmap"] = cv2.resize(heatmap, out_size)
        result["fire_mask"] = mask
        result["_overlay"] = overlay_heatmap(image, heatmap)  # for display only

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=config.BEST_MODEL_PATH)
    parser.add_argument("--gradcam", action="store_true", help="save heatmap and fire mask")
    parser.add_argument("--grid-size", type=int, default=None)
    parser.add_argument("--threshold", type=float, default=config.FIRE_THRESHOLD)
    args = parser.parse_args()

    result = detect_fire(args.image, args.weights, args.gradcam, args.grid_size, args.threshold)
    output = {k: result[k] for k in ("fire_probability", "label")}

    if args.gradcam:
        config.ensure_dirs()
        stem = args.image.stem
        mask_path = config.RESULTS_DIR / f"mask_{stem}.npy"
        heatmap_path = config.RESULTS_DIR / f"heatmap_{stem}.png"
        np.save(mask_path, result["fire_mask"])
        Image.fromarray(result["_overlay"]).save(heatmap_path)
        output["burning_cells"] = int(result["fire_mask"].sum())
        output["fire_mask"] = str(mask_path)
        output["heatmap"] = str(heatmap_path)

    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
