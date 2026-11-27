
"""
demo.py - Demonstration finale du systeme FireWatch.

Deux modes :
  - images  : CNN + VLM + Decision Tree avec de vraies images.
  - valeurs : Decision Tree avec des valeurs de demonstration.

Usage :
    python decision_tree/demo.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from alert_core import (
    ACTIONS,
    HUMIDITY_PCT,
    OUTPUT_DIR,
    WIND_KMH,
)
from pipeline import decide_alert, run_pipeline


DEMO_DIR = Path(__file__).resolve().parent / "demo_images"

SCENARIOS = [
    {
        "nom": "Pas de feu, temps calme",
        "satellite": "no_fire.png",
        "photo": "photo_low_high.jpg",
        "p": 0.02,
        "vent": "Low",
        "humidite": "High",
    },
    {
        "nom": "Feu, vent faible, humidite haute",
        "satellite": "fire_small.png",
        "photo": "photo_low_high.jpg",
        "p": 0.98,
        "vent": "Low",
        "humidite": "High",
    },
    {
        "nom": "Feu, vent et humidite moyens",
        "satellite": "fire_large.png",
        "photo": "photo_medium_medium.jpg",
        "p": 0.99,
        "vent": "Medium",
        "humidite": "Medium",
    },
    {
        "nom": "Feu, vent fort, air sec",
        "satellite": "fire_large.png",
        "photo": "photo_high_low.jpg",
        "p": 0.99,
        "vent": "High",
        "humidite": "Low",
    },
]


COLORS = {
    "faible": "#4caf50",
    "modere": "#fbc02d",
    "modéré": "#fbc02d",
    "eleve": "#fb8c00",
    "élevé": "#fb8c00",
    "critique": "#d32f2f",
}


def run_scenario(s):
    sat = DEMO_DIR / s["satellite"]
    photo = DEMO_DIR / s["photo"]

    if sat.exists() and photo.exists():
        try:
            result = run_pipeline(sat, photo)
            result["mode"] = "images"
            return result

        except Exception as e:
            print(
                f"\n[!] Pipeline images impossible : "
                f"{type(e).__name__}: {e}"
            )
            print("[!] Passage au mode valeurs.")

    result = decide_alert(
        s["p"],
        WIND_KMH[s["vent"]],
        HUMIDITY_PCT[s["humidite"]],
    )

    result["mode"] = "valeurs"
    return result


def main():
    results = []

    print("\n" + "=" * 100)
    print("                 FIREWATCH - DEMONSTRATION DU SYSTEME D'ALERTE")
    print("=" * 100)

    for s in SCENARIOS:
        r = run_scenario(s)

        e = r["entrees"]
        level = r["niveau"]

        print("\n" + "-" * 100)
        print(f"SCENARIO : {s['nom']}")
        print(f"Mode     : {r['mode'].upper()}")
        print(f"Probabilite de feu : {e['fire_probability']:.2f}")
        print(f"Vitesse du vent    : {e['wind_speed_kmh']} km/h")
        print(f"Humidite           : {e['humidity_percent']} %")
        print(f"NIVEAU D'ALERTE    : {level.upper()}")
        print(f"ACTION RECOMMANDEE : {r['action']}")

        if r["mode"] == "images":
            print("\nInformations des modeles :")

            if "cnn" in r:
                print("CNN :", r["cnn"])

            if "meteo" in r:
                print("VLM :", r["meteo"])

        results.append((s["nom"], r))

    print("\n" + "=" * 100)
    print("RESUME DES ALERTES")
    print("=" * 100)

    for nom, r in results:
        print(f"{nom:40} -> {r['niveau'].upper():10} | {r['action']}")

    # Generation du graphique
    fig, axes = plt.subplots(
        1,
        len(results),
        figsize=(5 * len(results), 5),
    )

    for ax, (nom, r) in zip(axes, results):
        e = r["entrees"]
        level = r["niveau"]

        ax.set_facecolor(COLORS.get(level, "#607d8b"))
        ax.set_xticks([])
        ax.set_yticks([])

        ax.text(
            0.5,
            0.80,
            level.upper(),
            ha="center",
            fontsize=20,
            weight="bold",
            color="white",
            transform=ax.transAxes,
        )

        ax.text(
            0.5,
            0.48,
            f"P(feu) = {e['fire_probability']:.2f}\n"
            f"Vent = {e['wind_speed_kmh']} km/h\n"
            f"Humidite = {e['humidity_percent']} %",
            ha="center",
            fontsize=12,
            color="white",
            transform=ax.transAxes,
        )

        ax.text(
            0.5,
            0.15,
            r["mode"].upper(),
            ha="center",
            fontsize=10,
            weight="bold",
            color="white",
            transform=ax.transAxes,
        )

        ax.set_title(nom, fontsize=10, wrap=True)

    fig.suptitle(
        "FireWatch - Resultats des niveaux d'alerte",
        fontsize=16,
        weight="bold",
    )

    fig.tight_layout()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output = OUTPUT_DIR / "demo_scenarios.png"
    fig.savefig(output, dpi=130, bbox_inches="tight")
    plt.close(fig)

    print("\nGraphique genere :", output)
    print("\nDemonstration terminee.")


if __name__ == "__main__":
    main()
