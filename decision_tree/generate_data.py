"""
Build the training table of the decision tree.

Each row = one scenario:
  - a fire mask (random blobs, same size range as the CNN output)
  - weather values drawn in the range of the Algerian Forest Fires dataset
  - the spread predicted by the REAL LSTM of member 2
  - the alert level given by the expert rules of alert_core.py

Run from the repo root:
    python decision_tree/generate_data.py            # 3000 scenarios
    python decision_tree/generate_data.py --n 5000
"""

import argparse

import numpy as np
import pandas as pd

from alert_core import DATA_DIR, make_features, rule_based_level, load_lstm


def random_fire_mask(grid, rng):
    """
    Irregular fire mask like the CNN Grad-CAM output: 1 to 3 blobs, with an area
    between 136 and 819 cells out of 1024 (range measured in cnn/README.md).
    """
    area = int(136 + 683 * rng.beta(1.5, 2.5))          # mean ~ 390 cells
    yy, xx = np.mgrid[:grid, :grid]
    field = np.zeros((grid, grid))
    for _ in range(rng.integers(1, 4)):
        cy, cx = rng.uniform(0, grid, size=2)
        sigma = rng.uniform(3, 8)
        field += rng.uniform(0.5, 1.0) * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sigma ** 2))
    cutoff = np.sort(field.ravel())[-area]               # keep the `area` highest cells
    return (field >= cutoff).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=3000, help="number of scenarios")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fire-share", type=float, default=0.8,
                        help="share of scenarios where the CNN detects a fire")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    lstm = load_lstm()
    grid = lstm.GRID

    rows = []
    for i in range(args.n):
        # Weather in the range of the Algerian dataset (the LSTM was trained on it)
        wind = rng.uniform(6, 29)
        humidity = rng.uniform(21, 90)
        temperature = rng.uniform(22, 42)
        wind_dir = rng.uniform(0, 360)

        if rng.random() < args.fire_share:            # the CNN detects a fire
            prob = 0.5 + 0.5 * rng.beta(3, 1)
            spread = lstm.predict_spread(random_fire_mask(grid, rng),
                                         wind, wind_dir, humidity, steps=3)
        else:                                          # the CNN sees no fire
            prob = 0.5 * rng.beta(1, 3)
            spread = None

        f = make_features(prob, wind, humidity, temperature, spread)
        f["niveau_alerte"] = rule_based_level(f)
        rows.append(f)

        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{args.n} scenarios")

    df = pd.DataFrame(rows).round(4)
    DATA_DIR.mkdir(exist_ok=True)
    out = DATA_DIR / "scenarios.csv"
    df.to_csv(out, index=False)

    print(f"\nSaved {len(df)} scenarios -> {out}")
    print("\nAlert level distribution:")
    print(df["niveau_alerte"].value_counts())


if __name__ == "__main__":
    main()