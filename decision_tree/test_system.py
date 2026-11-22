"""
Tests du système complet (Membre 3) avec les VRAIS modèles :
fichiers, interfaces du CNN et du LSTM, arbre de décision, pipeline de bout en bout.

Depuis la racine du projet :
    python decision_tree/test_system.py

Chaque test affiche [OK] ou [ÉCHEC]. Le script se termine avec le code 1 si un test échoue.
"""

import sys

import joblib
import numpy as np
import pandas as pd

from alert_core import (CNN_WEIGHTS, FEATURES, LEVELS, ROOT, TREE_PATH, load_cnn,
                        load_lstm, make_features, rule_based_level)
from extract_demo_images import get_demo_images
from generate_data import random_fire_mask
from pipeline import run_pipeline

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(f"[{'OK' if ok else 'ÉCHEC'}] {name}" + (f"  ({detail})" if detail else ""))


def gain(spread):
    """Extra burning cells between now and t+3."""
    return spread["burning_cells"][-1] - spread["burning_cells"][0]


# ------------------------------------------------------------------ 1. fichiers
def test_files():
    lstm_weights = ROOT / "lstm" / "outputs" / "lstm_model.pt"
    check("Poids du CNN présents (cnn/models/best_efficientnet_b0.pt)", CNN_WEIGHTS.exists())
    check("Poids du LSTM présents (lstm/outputs/lstm_model.pt)", lstm_weights.exists())
    check("Arbre de décision entraîné (outputs/alert_tree.joblib)", TREE_PATH.exists())
    return CNN_WEIGHTS.exists() and lstm_weights.exists() and TREE_PATH.exists()


# ---------------------------------------------------------------------- 2. CNN
def test_cnn(cnn, grid, fire_img, nofire_img):
    r = cnn.detect_fire(fire_img, weights=CNN_WEIGHTS, grid_size=grid)
    check("CNN : image avec feu détectée (P >= 0.5)", r["fire_probability"] >= 0.5,
          f"P = {r['fire_probability']:.3f}")
    mask = r["fire_mask"]
    check(f"CNN : masque de forme ({grid}, {grid}) avec des 0 et des 1",
          mask.shape == (grid, grid) and set(np.unique(mask).tolist()) <= {0, 1})
    check("CNN : masque non vide quand un feu est détecté", int(mask.sum()) > 0,
          f"{int(mask.sum())} cellules")

    r0 = cnn.detect_fire(nofire_img, weights=CNN_WEIGHTS, grid_size=grid)
    check("CNN : image sans feu non détectée (P < 0.5)", r0["fire_probability"] < 0.5,
          f"P = {r0['fire_probability']:.3f}")
    check("CNN : masque vide quand il n'y a pas de feu", int(r0["fire_mask"].sum()) == 0)
    return mask


# --------------------------------------------------------------------- 3. LSTM
def test_lstm(lstm, grid, mask):
    calm = lstm.predict_spread(mask, 7, 90, 80, steps=3)
    check(f"LSTM : masques prédits de forme (3, {grid}, {grid})",
          calm["masks"].shape == (3, grid, grid))
    check("LSTM : 4 valeurs de cellules en feu (t0, t+1, t+2, t+3)",
          len(calm["burning_cells"]) == 4, str(calm["burning_cells"]))
    cells = calm["burning_cells"]
    check("LSTM : un feu ne s'éteint pas (cellules non décroissantes)",
          all(b >= a for a, b in zip(cells, cells[1:])))

    wild = lstm.predict_spread(mask, 27, 90, 22, steps=3)
    check("LSTM : plus de propagation avec vent fort et air sec",
          gain(wild) > gain(calm), f"+{gain(wild)} contre +{gain(calm)} cellules")

    dry = lstm.predict_spread(mask, 15, 90, 20, steps=3)
    humid = lstm.predict_spread(mask, 15, 90, 90, steps=3)
    check("LSTM : l'humidité ralentit la propagation",
          gain(dry) > gain(humid), f"air sec +{gain(dry)} contre humide +{gain(humid)}")


# -------------------------------------------------------------------- 4. arbre
def test_tree(lstm, grid):
    bundle = joblib.load(TREE_PATH)
    model = bundle["model"]
    check("Arbre : mêmes variables que le pipeline", bundle["features"] == FEATURES)
    check("Arbre : les 4 niveaux d'alerte sont connus", set(model.classes_) == set(LEVELS))

    # 300 NEW scenarios (other seed than the training data)
    rng = np.random.default_rng(2024)
    rows = []
    for _ in range(300):
        wind, hum, temp = rng.uniform(6, 29), rng.uniform(21, 90), rng.uniform(22, 42)
        if rng.random() < 0.8:
            prob = 0.5 + 0.5 * rng.beta(3, 1)
            spread = lstm.predict_spread(random_fire_mask(grid, rng), wind,
                                         rng.uniform(0, 360), hum, steps=3)
        else:
            prob, spread = 0.5 * rng.beta(1, 3), None
        f = make_features(prob, wind, hum, temp, spread)
        f["niveau"] = rule_based_level(f)
        rows.append(f)
    df = pd.DataFrame(rows)
    pred = model.predict(df[FEATURES])

    acc = float((pred == df["niveau"].to_numpy()).mean())
    check("Arbre : au moins 90 % d'accord avec les règles sur 300 nouveaux scénarios",
          acc >= 0.90, f"{acc:.1%}")

    no_fire = (df["fire_probability"] < 0.5).to_numpy()
    too_high = int(np.isin(pred[no_fire], ["élevé", "critique"]).sum())
    check("Arbre : jamais d'alerte élevée ou critique quand aucun feu n'est détecté",
          too_high == 0, f"{too_high} erreur(s) sur {int(no_fire.sum())} scénarios sans feu")


# ----------------------------------------------------------- 5. bout en bout
def test_pipeline(fire_img, nofire_img):
    r0 = run_pipeline(nofire_img, 8, 0, 70, 25)
    check("Pipeline : image sans feu -> alerte faible", r0["niveau"] == "faible", r0["niveau"])

    calm = run_pipeline(fire_img, 7, 0, 80, 24)
    severe = run_pipeline(fire_img, 27, 90, 22, 38)
    check("Pipeline : l'alerte monte avec la gravité de la météo",
          LEVELS.index(severe["niveau"]) > LEVELS.index(calm["niveau"]),
          f"{calm['niveau']} -> {severe['niveau']}")
    check("Pipeline : feu + météo extrême -> élevé ou critique",
          severe["niveau"] in ("élevé", "critique"), severe["niveau"])

    try:
        run_pipeline(fire_img, 0, 0, 100, -5)       # no wind, saturated air, cold
        run_pipeline(fire_img, 60, 359, 0, 50)      # wind above the training range
        ok = True
    except Exception as exc:                        # noqa: BLE001
        ok, detail = False, repr(exc)
    check("Pipeline : valeurs météo extrêmes sans erreur", ok, "" if ok else detail)


def main():
    print("== 1. Fichiers ==")
    if not test_files():
        print("\nFichiers manquants : arrêt des tests.")
        sys.exit(1)

    cnn, lstm = load_cnn(), load_lstm()
    grid = lstm.GRID
    fire_img, nofire_img = get_demo_images()

    print("\n== 2. CNN ==")
    mask = test_cnn(cnn, grid, fire_img, nofire_img)
    print("\n== 3. LSTM ==")
    test_lstm(lstm, grid, mask)
    print("\n== 4. Arbre de décision ==")
    test_tree(lstm, grid)
    print("\n== 5. Pipeline complet ==")
    test_pipeline(fire_img, nofire_img)

    passed = sum(RESULTS)
    print(f"\nRésultat : {passed}/{len(RESULTS)} tests réussis")
    sys.exit(0 if passed == len(RESULTS) else 1)


if __name__ == "__main__":
    main()