"""
pipeline.py - Image satellite + photo au sol -> CNN + VLM -> arbre -> alerte.

« Resultats du CNN + resultats du VLM -> arbre -> alerte »

Usage :
    python decision_tree/pipeline.py --image tile.png --photo photo.jpg
"""

#pipeline.py :Charge le modèle entraîné et l'utilise avec les résultats du CNN et du VLM. 
import argparse
import json

import joblib
import pandas as pd

from alert_core import (ACTIONS, FEATURES, HUMIDITY_PCT, TREE_PATH, WIND_KMH,
                        get_weather, load_cnn)

#Au début, aucun modèle n'est chargé.
_TREE = None

#rôle : fonction retourne le modèle chargé de Decision Tree entraîné.par train_tree.py.
def load_tree():
    global _TREE
    if _TREE is None:
        if not TREE_PATH.exists():
            raise FileNotFoundError(
                "Arbre introuvable. Lance : python decision_tree/generate_data.py "
                "puis python decision_tree/train_tree.py")
        #Charger le modèle
        _TREE = joblib.load(TREE_PATH)
    return _TREE

#effectue la prédiction avec le Decision Tree.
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


#prend les résultats déjà calculés du CNN et du VLM -> niveau d'alerte.
def run_from_results(cnn_result, vlm_result):
    """cnn_result : {"fire_probability": 0.98, ...}
    vlm_result : {"wind_speed": "High", "humidity": "Low"}
            ou {"wind_kmh": 45, "humidity_pct": 25}"""
    p = float(cnn_result["fire_probability"])
    if "wind_kmh" in vlm_result:
        wind, hum = vlm_result["wind_kmh"], vlm_result["humidity_pct"]
    else:
        wind = WIND_KMH[vlm_result["wind_speed"]]
        hum = HUMIDITY_PCT[vlm_result["humidity"]]
    return decide_alert(p, wind, hum)

#coordonne CNN, VLM et Decision Tree.
def run_pipeline(satellite_image, ground_photo, allow_model=False):
    """Pipeline complet : deux images en entree, un niveau d'alerte en sortie."""
    #charger le CNN qui vient de alert_core.py.
    detect_fire = load_cnn()
    #analyser l'image satellite
    fire = detect_fire(str(satellite_image))
    #récupérer les données météorologiques
    weather = get_weather(ground_photo, allow_model=allow_model)
    #transmettre les trois inputs au Decision Tree
    result = decide_alert(fire["fire_probability"],
                        weather["wind_kmh"], weather["humidity_pct"])
    result["cnn"] = fire
    result["meteo"] = weather
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--p", type=float, required=True, help="P(feu) donnee par le CNN")
    ap.add_argument("--wind-level", choices=list(WIND_KMH), help="niveau de vent du VLM")
    ap.add_argument("--humidity-level", choices=list(HUMIDITY_PCT), help="niveau d'humidite du VLM")
    ap.add_argument("--wind", type=float, help="vent en km/h (au lieu du niveau)")
    ap.add_argument("--humidity", type=float, help="humidite en %% (au lieu du niveau)")
    a = ap.parse_args()

    wind = a.wind if a.wind is not None else WIND_KMH[a.wind_level or "Medium"]
    hum = a.humidity if a.humidity is not None else HUMIDITY_PCT[a.humidity_level or "Medium"]
    print(json.dumps(decide_alert(a.p, wind, hum), indent=2, ensure_ascii=False))