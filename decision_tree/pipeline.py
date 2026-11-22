"""
Full pipeline: satellite image + weather  ->  CNN -> LSTM -> decision tree -> alert.

Run from the repo root:
    python decision_tree/pipeline.py --image path/to/tile.jpg \
        --wind 22 --wind-dir 90 --humidity 25 --temp 36

wind-dir = direction the wind blows TOWARD (0 = east/right, 90 = south/down,
180 = west/left, 270 = north/up), same convention as lstm/src/predict.py.

From Python (e.g. for a Streamlit demo):
    from pipeline import run_pipeline
    result = run_pipeline("tile.jpg", 22, 90, 25, 36)
    result["niveau"], result["action"]
"""

import argparse

import joblib
import pandas as pd

from alert_core import (ACTIONS, CNN_WEIGHTS, FIRE_THRESHOLD, TREE_PATH, load_cnn,
                        load_lstm, make_features)


def run_pipeline(image_path, wind_speed_kmh, wind_dir_deg, humidity_percent,
                 temperature_c):
    if not CNN_WEIGHTS.exists():
        raise FileNotFoundError(f"CNN weights not found: {CNN_WEIGHTS}\n"
                                "Ask member 1 for best_efficientnet_b0.pt and put it in cnn/models/")
    if not TREE_PATH.exists():
        raise FileNotFoundError("Tree not trained yet. Run generate_data.py then train_tree.py first.")

    cnn = load_cnn()
    lstm = load_lstm()

    # 1) CNN: is there a fire? where?  (mask already resized to the LSTM grid)
    detection = cnn.detect_fire(image_path, weights=CNN_WEIGHTS, grid_size=lstm.GRID)
    prob = detection["fire_probability"]

    # 2) LSTM: how will it spread? (only if a fire is detected)
    spread = None
    if prob >= FIRE_THRESHOLD:
        spread = lstm.predict_spread(detection["fire_mask"], wind_speed_kmh,
                                     wind_dir_deg, humidity_percent, steps=3)

    # 3) Decision tree: alert level
    features = make_features(prob, wind_speed_kmh, humidity_percent,
                             temperature_c, spread)
    bundle = joblib.load(TREE_PATH)
    X = pd.DataFrame([features])[bundle["features"]]
    level = bundle["model"].predict(X)[0]

    return {"niveau": level, "action": ACTIONS[level], "features": features,
            "cnn": detection, "spread": spread}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", required=True)
    parser.add_argument("--wind", type=float, required=True, help="wind speed (km/h)")
    parser.add_argument("--wind-dir", type=float, default=0.0, help="direction wind blows toward (deg)")
    parser.add_argument("--humidity", type=float, required=True, help="relative humidity (%%)")
    parser.add_argument("--temp", type=float, required=True, help="temperature (C)")
    args = parser.parse_args()

    r = run_pipeline(args.image, args.wind, args.wind_dir, args.humidity, args.temp)
    f = r["features"]

    print("\n=== CNN ===")
    print(f"  fire probability : {f['fire_probability']:.3f}  ({r['cnn']['label']})")
    print(f"  burning cells    : {f['burning_now'] * 100:.1f}% of the grid")
    print("=== LSTM ===")
    if r["spread"] is None:
        print("  no fire detected, no spread computed")
    else:
        print(f"  burning cells now, t+1, t+2, t+3 : {r['spread']['burning_cells']}")
        print(f"  extra burning area by t+3        : {f['spread_gain'] * 100:.1f}% of the grid")
    print("=== ALERTE ===")
    print(f"  niveau : {r['niveau'].upper()}")
    print(f"  action : {r['action']}\n")


if __name__ == "__main__":
    main()