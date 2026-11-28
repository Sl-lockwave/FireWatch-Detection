"""
generate_data.py - Genere les scenarios d'entrainement de l'arbre.

Aucun dataset ne contient de niveaux d'alerte : le tableau est GENERE.
Chaque ligne = un scenario (3 variables) + le niveau donne par les regles expertes.

    fire_probability : comme la sortie du CNN
    wind_speed_kmh   : comme la sortie du VLM (10 / 25 / 45) ou continu (0-60)
    humidity_percent : comme la sortie du VLM (25 / 50 / 80) ou continu (10-95)

Usage :  python decision_tree/generate_data.py [--n 3000] [--seed 42]
"""
"""
1. Génération des valeurs : Probabilité du feu + Vent + Humidité
2. Application des règles expertes :Fonction rule_alert()
3. Création du dataset :3 000 scénarios avec 4 colonnes
4. Enregistrement CSV :Dataset prêt pour l'entraînement du Decision Tree
"""
import argparse

import numpy as np
import pandas as pd

from alert_core import (DATA_DIR, SCENARIOS_CSV, HUMIDITY_PCT, WIND_KMH,
                        rule_alert)

NO_FIRE_SHARE = 0.20       # 20 % de scenarios sans feu
VLM_VALUES_SHARE = 0.50    # moitie des scenarios avec les valeurs exactes du VLM


def generate(n=3000, seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):

        # --- sortie du CNN

        if rng.random() < NO_FIRE_SHARE:
            p = rng.uniform(0.0, 0.5)                      # pas de feu
        else:
            if rng.random() < 0.5:
                p = rng.uniform(0.5, 1.0)                  # feu, confirmation variable
            else:
                p = 0.5 + 0.5 * rng.beta(5, 1.5)           # feu, souvent bien confirme


        # --- sortie du VLM (valeurs discretes) ou meteo continue

        if rng.random() < VLM_VALUES_SHARE:
            wind = rng.choice(list(WIND_KMH.values()))
            hum = rng.choice(list(HUMIDITY_PCT.values()))
        else:
            wind = rng.uniform(0, 60)       # le VLM peut renvoyer 45 : plage elargie
            hum = rng.uniform(10, 95)

        # Création d'un scénario

        rows.append({
            "fire_probability": round(float(p), 4),
            "wind_speed_kmh": round(float(wind), 1),
            "humidity_percent": round(float(hum), 1),
            "alert": rule_alert(p, wind, hum),
        })
    return pd.DataFrame(rows)

        #les instructions suivantes seront exécutées lorsque tu lances directement ce fichier
        #ex : python decision_tree/generate_data.py --n 5000 --seed 42
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    #génère les scénarios. et enregistre le dataset au format CSV.

    df = generate(args.n, args.seed)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(SCENARIOS_CSV, index=False)

    #affiche :le  nombre de scénarios générés. et Le nombre de scénarios appartenant à chaque niveau d'alerte.

    print(f"{len(df)} scenarios -> {SCENARIOS_CSV}")
    print(df["alert"].value_counts().to_string())