"""
pipeline.py - Image satellite + photo au sol -> CNN + VLM -> arbre -> alerte.

    satellite image  -> CNN ----------\
                                       +-> arbre de decision -> niveau d'alerte
    photo au sol     -> VLM ----------/

Usage :
    python decision_tree/pipeline.py --image tile.png --photo photo.jpg
"""
import argparse
import json

import joblib
import pandas as pd

from alert_core import (ACTIONS, FEATURES, TREE_PATH, get_weather, load_cnn)

_TREE = None


def load_tree():
    global _TREE
    if _TREE is None:
        if not TREE_PATH.exists():
            raise FileNotFoundError(
                "Arbre introuvable. Lance : python decision_tree/generate_data.py "
                "puis python decision_tree/train_tree.py")
        _TREE = joblib.load(TREE_PATH)
    return _TREE


def decide_alert(fire_probability, wind_kmh, humidity_pct):
    """Applique l'arbre a 3 valeurs numeriques -> dict(niveau, action, entrees)."""
    x = pd.DataFrame([[fire_probability, wind_kmh, humidity_pct]], columns=FEATURES)
    level = str(load_tree().predict(x)[0])
    return {
        "niveau": level,
        "action": ACTIONS[level],
        "entrees": {"fire_probability": round(float(fire_probability), 4),
                    "wind_speed_kmh": wind_kmh,
                    "humidity_percent": humidity_pct},
    }


def run_pipeline(satellite_image, ground_photo, allow_model=False):
    """Pipeline complet : deux images en entree, un niveau d'alerte en sortie."""
    detect_fire = load_cnn()
    fire = detect_fire(str(satellite_image))
    weather = get_weather(ground_photo, allow_model=allow_model)

    result = decide_alert(fire["fire_probability"],
                          weather["wind_kmh"], weather["humidity_pct"])
    result["cnn"] = fire
    result["meteo"] = weather
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="image satellite (Sentinel-2 fausses couleurs)")
    ap.add_argument("--photo", required=True, help="photo au sol avec panache de fumee")
    ap.add_argument("--gpu", action="store_true", help="autoriser LLaVA (GPU) au lieu du CSV")
    args = ap.parse_args()
    print(json.dumps(run_pipeline(args.image, args.photo, allow_model=args.gpu),
                     indent=2, ensure_ascii=False))