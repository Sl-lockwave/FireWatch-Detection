"""
Prediction: the only file the other modules (and the platform) need.

Main function:
    predict_spread(mask, wind_speed_kmh, wind_dir_deg, humidity_percent, steps=3)

Test from the lstm folder:  python src/predict.py
"""

import os

import numpy as np
import torch
import torch.nn.functional as F

from data_pipeline import GRID, HUMIDITY_EFFECT   # same settings as the training data
from lstm_model import FireConvLSTM

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE, "..", "outputs", "lstm_model.pt")

INPUT_LEN = 3               # the model reads 3 pages (same as in train_lstm.py)
WS_MAX = 29.0               # strongest wind speed (km/h) in the Algerian dataset
DEFAULT_THRESHOLD = 0.2     # cut-off chosen on the validation fires in evaluate.py

_cache = {}                 # keeps the model in memory, so we load it only once


def load_model():
    if "model" not in _cache:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = FireConvLSTM().to(device)
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        model.eval()
        _cache["model"] = (model, device)
    return _cache["model"]


def to_grid(mask):
    """Turn a fire mask of ANY size into a GRID x GRID mask of 0 and 1."""
    m = np.squeeze(np.asarray(mask, dtype=np.float32))
    m = torch.from_numpy((m >= 0.5).astype(np.float32))[None, None]   # (1, 1, H, W)
    # A cell burns if ANY pixel inside its block burns (so small fires don't vanish)
    m = F.adaptive_max_pool2d(m, (GRID, GRID))
    return m[0, 0].numpy()


def conditions_from_weather(wind_speed_kmh, wind_dir_deg, humidity_percent):
    """
    Convert real weather values into the 3 numbers the model was trained with.
    wind_dir_deg = direction the wind blows TOWARD, assuming north is up in the mask:
        0 = right (east), 90 = down (south), 180 = left (west), 270 = up (north)
    """
    strength = min(wind_speed_kmh / WS_MAX, 1.0)
    angle = np.deg2rad(wind_dir_deg)
    wind_x = strength * np.cos(angle)
    wind_y = strength * np.sin(angle)
    humidity = (humidity_percent / 100) * HUMIDITY_EFFECT
    return wind_x, wind_y, humidity


def predict_spread_from_conditions(mask, wind_x, wind_y, humidity,
                                   steps=3, threshold=DEFAULT_THRESHOLD):
    """Same as predict_spread, but with the model's own weather numbers."""
    model, device = load_model()

    start = to_grid(mask)
    history = [start] * INPUT_LEN     # we only know ONE page, so we repeat it 3 times
    cond = np.array([wind_x, wind_y, humidity], dtype=np.float32)

    all_probs, all_masks = [], []
    for _ in range(steps):
        # Build the input: 3 pages x 4 sheets (fire + wind_x + wind_y + humidity)
        x = np.zeros((INPUT_LEN, 4, GRID, GRID), dtype=np.float32)
        x[:, 0] = np.stack(history[-INPUT_LEN:])
        x[:, 1:] = cond[None, :, None, None]

        with torch.no_grad():
            scores = model(torch.from_numpy(x)[None].to(device))   # (1, 1, GRID, GRID)
        probs = torch.sigmoid(scores)[0, 0].cpu().numpy()

        # A burning cell stays burning, so keep the old fire and add the new squares
        new_mask = np.maximum(history[-1], (probs >= threshold).astype(np.float32))

        history.append(new_mask)               # the prediction becomes the next input
        all_probs.append(probs)
        all_masks.append(new_mask.astype(np.uint8))

    return {
        "start_mask": start.astype(np.uint8),    # (GRID, GRID)
        "probabilities": np.array(all_probs),    # (steps, GRID, GRID), values 0 to 1
        "masks": np.array(all_masks),            # (steps, GRID, GRID), 0 or 1
        "burning_cells": [int(start.sum())] + [int(m.sum()) for m in all_masks],
    }


def predict_spread(mask, wind_speed_kmh, wind_dir_deg, humidity_percent,
                   steps=3, threshold=DEFAULT_THRESHOLD):
    """
    mask             : fire mask from the CNN, any size, 0/1 (or probabilities)
    wind_speed_kmh   : wind speed in km/h
    wind_dir_deg     : direction the wind blows toward (0 = right, 90 = down, ...)
    humidity_percent : relative humidity, 0 to 100
    steps            : how many steps ahead to predict
    """
    wind_x, wind_y, humidity = conditions_from_weather(
        wind_speed_kmh, wind_dir_deg, humidity_percent)
    return predict_spread_from_conditions(mask, wind_x, wind_y, humidity, steps, threshold)


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from train_lstm import load_data, split_by_fire

    # Take a fire the model never saw, and use only its FIRST page as the "CNN mask"
    pictures, conditions = load_data()
    _, _, test_ids = split_by_fire(pictures.shape[0])
    k = test_ids[0]

    wind_x, wind_y, humidity = conditions[k]
    result = predict_spread_from_conditions(pictures[k, 0], wind_x, wind_y, humidity, steps=3)

    print("Burning cells (now, t+1, t+2, t+3):")
    print("  predicted:", result["burning_cells"])
    print("  real     :", [int(pictures[k, t].sum()) for t in range(4)])

    # Picture: real fire on the first row, predicted probabilities and masks below
    os.makedirs(os.path.join(BASE, "..", "outputs"), exist_ok=True)
    fig, axes = plt.subplots(3, 4, figsize=(10, 7.5))
    axes[0, 0].imshow(result["start_mask"], cmap="hot", vmin=0, vmax=1)
    axes[0, 0].set_title("input mask")
    axes[1, 0].axis("off")
    axes[2, 0].axis("off")
    for s in range(3):
        axes[0, s + 1].imshow(pictures[k, s + 1], cmap="hot", vmin=0, vmax=1)
        axes[0, s + 1].set_title(f"real t+{s + 1}")
        axes[1, s + 1].imshow(result["probabilities"][s], cmap="hot", vmin=0, vmax=1)
        axes[1, s + 1].set_title(f"probabilities t+{s + 1}")
        axes[2, s + 1].imshow(result["masks"][s], cmap="hot", vmin=0, vmax=1)
        axes[2, s + 1].set_title(f"predicted mask t+{s + 1}")
    for ax in axes.ravel():
        ax.axis("off")
    out = os.path.join(BASE, "..", "outputs", "predict_demo.png")
    plt.savefig(out, dpi=100, bbox_inches="tight")
    print("Saved:", os.path.normpath(out))