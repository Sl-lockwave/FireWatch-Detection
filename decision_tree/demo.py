"""
Démonstration finale : 4 scénarios passés dans le pipeline complet
(CNN -> LSTM -> arbre de décision).

Depuis la racine du projet :
    python decision_tree/demo.py
Les deux images de démonstration sont alors extraites automatiquement de
cnn/results/gradcam_examples.png. Pour utiliser vos propres images :
    python decision_tree/demo.py --fire chemin/image_feu.jpg --nofire chemin/image_sans_feu.jpg

Affiche un tableau récapitulatif et enregistre decision_tree/outputs/demo_scenarios.png
(une colonne par scénario : image, carte Grad-CAM du CNN, propagation prédite par le LSTM).
"""

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from PIL import Image

from alert_core import OUT_DIR
from pipeline import run_pipeline

# LSTM panel: 0 = no fire, 1 = burning now (t0), 2 = cells added by t+3
SPREAD_CMAP = ListedColormap(["#000000", "#8b0000", "#ffd400"])

COLORS = {"faible": "#2e9e44", "modéré": "#c9a000", "élevé": "#e67e22", "critique": "#c0392b"}

# (nom, image, vent km/h, direction du vent °, humidité %, température °C)
SCENARIOS = [
    ("1. Pas de feu, temps calme",         "nofire",  8,  0, 70, 25),
    ("2. Feu, air humide et frais",        "fire",    7,  0, 80, 24),
    ("3. Feu, conditions moyennes",        "fire",   16, 90, 45, 31),
    ("4. Feu, vent fort, air sec, chaud",  "fire",   27, 90, 22, 38),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fire", help="image satellite avec feu (optionnel)")
    parser.add_argument("--nofire", help="image satellite sans feu (optionnel)")
    args = parser.parse_args()

    fire, nofire = args.fire, args.nofire
    if not (fire and nofire):
        from extract_demo_images import get_demo_images
        fire, nofire = get_demo_images()
    images = {"fire": fire, "nofire": nofire}

    runs = []
    for name, key, wind, wind_dir, humidity, temp in SCENARIOS:
        r = run_pipeline(images[key], wind, wind_dir, humidity, temp)
        runs.append((name, images[key], (wind, humidity, temp), r))

    # ------------------------------------------------------------- tableau
    print(f"\n{'Scénario':38s} {'P(feu)':>7s}  {'cellules (t0 -> t+3)':>21s}  Alerte")
    print("-" * 85)
    for name, _, _, r in runs:
        f = r["features"]
        if r["spread"] is None:
            cells = "-"
        else:
            cells = f"{r['spread']['burning_cells'][0]} -> {r['spread']['burning_cells'][-1]}"
        print(f"{name:38s} {f['fire_probability']:7.2f}  {cells:>21s}  {r['niveau'].upper()}")

    # -------------------------------------------------------------- figure
    fig, axes = plt.subplots(3, len(runs), figsize=(3.4 * len(runs), 10))
    for col, (name, path, (wind, humidity, temp), r) in enumerate(runs):
        axes[0, col].imshow(Image.open(path).convert("RGB"))
        axes[0, col].set_title(f"{name}\nvent {wind:.0f} km/h · humidité {humidity:.0f} % · {temp:.0f} °C",
                               fontsize=9)

        overlay = r["cnn"].get("_overlay")
        axes[1, col].imshow(overlay if overlay is not None else r["cnn"]["heatmap"])
        axes[1, col].set_title(f"CNN : P(feu) = {r['features']['fire_probability']:.2f}", fontsize=9)

        if r["spread"] is None:
            shown = np.zeros_like(r["cnn"]["fire_mask"])
            axes[2, col].set_title("LSTM : pas de feu, pas de propagation", fontsize=9)
        else:
            start = r["spread"]["start_mask"]
            final = r["spread"]["masks"][-1]
            shown = np.where(start == 1, 1, np.where(final == 1, 2, 0))
            added = r["spread"]["burning_cells"][-1] - r["spread"]["burning_cells"][0]
            axes[2, col].set_title(f"LSTM : +{added} cellules en feu à t+3", fontsize=9)
        axes[2, col].imshow(shown, cmap=SPREAD_CMAP, vmin=0, vmax=2, interpolation="nearest")
        axes[2, col].set_xlabel(f"ALERTE : {r['niveau'].upper()}", fontsize=13,
                                fontweight="bold", color=COLORS[r["niveau"]])

    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    axes[0, 0].set_ylabel("Image satellite")
    axes[1, 0].set_ylabel("CNN (Grad-CAM)")
    axes[2, 0].set_ylabel("LSTM (t+3)")

    fig.legend(handles=[Patch(color="#000000", label="pas de feu"),
                        Patch(color="#8b0000", label="feu actuel (t0)"),
                        Patch(color="#ffd400", label="propagation prédite (t+3)")],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.03), frameon=False)

    OUT_DIR.mkdir(exist_ok=True)
    out = OUT_DIR / "demo_scenarios.png"
    plt.savefig(out, dpi=130, bbox_inches="tight")
    print(f"\nFigure enregistrée : {out}")


if __name__ == "__main__":
    main()