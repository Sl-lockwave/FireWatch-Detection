"""
Builds the two demo images (one fire, one no fire) automatically, from the
satellite tiles shown in cnn/results/gradcam_examples.png (already in the repo).

How it works:
  1. finds the left column of that figure (the original satellite images);
  2. crops every tile and saves it in decision_tree/demo_images/candidates/;
  3. runs the real CNN on each tile and keeps the most "fire" tile as feu.jpg
     and the most "no fire" tile as sans_feu.jpg.

Called by demo.py when no --fire / --nofire is given. Can also be run alone:
    python decision_tree/extract_demo_images.py
"""

import numpy as np
from PIL import Image

from alert_core import CNN_WEIGHTS, HERE, ROOT, load_cnn

SOURCE = ROOT / "cnn" / "results" / "gradcam_examples.png"
DEMO_DIR = HERE / "demo_images"
FIRE_PATH = DEMO_DIR / "feu.jpg"
NOFIRE_PATH = DEMO_DIR / "sans_feu.jpg"


def _runs(flags, min_len, max_gap=0):
    """Start/end indices of the stretches of True in `flags` (small gaps are bridged)."""
    runs, start = [], None
    for i, f in enumerate(list(flags) + [False]):
        if f and start is None:
            start = i
        elif not f and start is not None:
            runs.append([start, i])
            start = None
    merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] <= max_gap:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    return [tuple(r) for r in merged if r[1] - r[0] >= min_len]


def crop_left_column(png_path):
    """Return the list of tiles (PIL images) of the left column of the figure."""
    img = Image.open(png_path).convert("RGB")
    arr = np.asarray(img).astype(int)
    non_white = (arr < 245).any(axis=2)

    # Columns of the figure: stretches of x with enough non-white pixels
    col_runs = _runs(non_white.mean(axis=0) > 0.15, min_len=40, max_gap=6)
    if not col_runs:
        raise RuntimeError("could not find the image panels in " + str(png_path))
    x0, x1 = col_runs[0]                                   # left column

    # Tiles of that column: stretches of y that are almost fully filled
    row_runs = _runs(non_white[:, x0:x1].mean(axis=1) > 0.8, min_len=40, max_gap=6)
    tiles = [img.crop((x0 + 2, y0 + 2, x1 - 2, y1 - 2)) for y0, y1 in row_runs]
    if len(tiles) < 2:
        raise RuntimeError("found fewer than 2 tiles in " + str(png_path))
    return tiles


def build_demo_images():
    """Crop the tiles, score them with the real CNN, save feu.jpg / sans_feu.jpg."""
    if not SOURCE.exists():
        raise FileNotFoundError(f"{SOURCE} not found. Run: git pull origin main")
    if not CNN_WEIGHTS.exists():
        raise FileNotFoundError(f"CNN weights not found: {CNN_WEIGHTS}")

    cand_dir = DEMO_DIR / "candidates"
    cand_dir.mkdir(parents=True, exist_ok=True)
    cnn = load_cnn()

    scored = []
    for i, tile in enumerate(crop_left_column(SOURCE), start=1):
        path = cand_dir / f"tile_{i}.jpg"
        tile.save(path, quality=95)
        prob = cnn.detect_fire(path, weights=CNN_WEIGHTS, with_gradcam=False)["fire_probability"]
        scored.append((prob, path))
        print(f"  tile {i}: P(fire) = {prob:.3f}")

    fire_prob, fire_src = max(scored)
    nofire_prob, nofire_src = min(scored)
    Image.open(fire_src).save(FIRE_PATH, quality=95)
    Image.open(nofire_src).save(NOFIRE_PATH, quality=95)

    if fire_prob < 0.5 or nofire_prob >= 0.5:
        print("  WARNING: the tiles do not contain a clear fire / no-fire pair; "
              f"look at the images in {cand_dir}")
    print(f"  fire image    -> {FIRE_PATH}  (P = {fire_prob:.3f})")
    print(f"  no-fire image -> {NOFIRE_PATH}  (P = {nofire_prob:.3f})")
    return str(FIRE_PATH), str(NOFIRE_PATH)


def get_demo_images():
    """Use the existing demo images if present, otherwise build them."""
    if FIRE_PATH.exists() and NOFIRE_PATH.exists():
        return str(FIRE_PATH), str(NOFIRE_PATH)
    print("Building the demo images from cnn/results/gradcam_examples.png ...")
    return build_demo_images()


if __name__ == "__main__":
    build_demo_images()