"""
Shared logic of the alert module (Member 3).

Used by generate_data.py, train_tree.py and pipeline.py, so that the features
are built EXACTLY the same way for training and for the real demo.

All thresholds are in this file: change them here, then re-run
generate_data.py and train_tree.py.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # repo root
HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
OUT_DIR = HERE / "outputs"
TREE_PATH = OUT_DIR / "alert_tree.joblib"
CNN_WEIGHTS = ROOT / "cnn" / "models" / "best_efficientnet_b0.pt"   # given by member 1, not in git

# ---------------------------------------------------------------- alert levels
LEVELS = ["faible", "modéré", "élevé", "critique"]      # ordered, lowest first
ACTIONS = {
    "faible":   "Surveillance normale.",
    "modéré":   "Vigilance renforcée, vérification sur le terrain.",
    "élevé":    "Alerte : préparer l'évacuation des zones menacées.",
    "critique": "Évacuation immédiate des zones menacées.",
}

FIRE_THRESHOLD = 0.5     # same threshold as the CNN (see cnn/results/metrics_*.json)
CONFIDENT_PROB = 0.7     # below this, the detection is too uncertain to exceed "modéré"

# ------------------------------------------------------------------- features
FEATURES = [
    "fire_probability",    # CNN : P(fire) of the image
    "burning_now",         # CNN mask : fraction of grid cells burning now
    "burning_t3",          # LSTM : fraction of grid cells burning at t+3
    "spread_gain",         # LSTM : extra fraction of the grid burning at t+3 (t+3 minus now)
    "wind_speed_kmh",      # weather
    "humidity_percent",    # weather
    "temperature_c",       # weather
]


def make_features(fire_probability, wind_speed_kmh, humidity_percent,
                  temperature_c, spread=None):
    """
    Build the feature dict of ONE scenario.

    spread : the dict returned by lstm predict_spread(), or None when the CNN
             detected no fire (then nothing is burning and nothing spreads).
    """
    if spread is None:
        burning_now = burning_t3 = 0.0
    else:
        n_cells = spread["start_mask"].size
        burning_now = spread["burning_cells"][0] / n_cells
        burning_t3 = spread["burning_cells"][-1] / n_cells

    return {
        "fire_probability": float(fire_probability),
        "burning_now": float(burning_now),
        "burning_t3": float(burning_t3),
        "spread_gain": float(burning_t3 - burning_now),
        "wind_speed_kmh": float(wind_speed_kmh),
        "humidity_percent": float(humidity_percent),
        "temperature_c": float(temperature_c),
    }


# ---------------------------------------------------------------------- rules
def weather_points(f):
    """0 to 3 points: one per dangerous weather condition."""
    return (int(f["wind_speed_kmh"] >= 20)
            + int(f["humidity_percent"] <= 30)
            + int(f["temperature_c"] >= 35))


def rule_based_level(f):
    """
    Expert rules used to LABEL the training scenarios (the dataset has no
    alert levels). The decision tree then learns a compact version of them.

    No fire detected : faible (modéré if the weather is very dangerous).
    Fire detected    : score = size at t+3 (0-2) + spread gain (0-2) + weather (0-3)
                       0-1 -> modéré | 2-3 -> élevé | 4+ -> critique
                       a weak detection (P < CONFIDENT_PROB) is capped at modéré.
    """
    w = weather_points(f)

    if f["fire_probability"] < FIRE_THRESHOLD:
        return "modéré" if w >= 2 else "faible"

    score = w
    # The CNN masks are large (136-819 of 1024 cells, mean ~403), so the size
    # thresholds are high; the spread gain does not depend on the starting size.
    score += 2 if f["burning_t3"] >= 0.60 else 1 if f["burning_t3"] >= 0.35 else 0
    score += 2 if f["spread_gain"] >= 0.15 else 1 if f["spread_gain"] >= 0.05 else 0

    level = 1 if score <= 1 else 2 if score <= 3 else 3
    if f["fire_probability"] < CONFIDENT_PROB:
        level = min(level, 1)
    return LEVELS[level]


# -------------------------------------------------------- loaders (CNN / LSTM)
def load_lstm():
    """
    The LSTM code uses flat imports (data_pipeline, lstm_model), so lstm/src
    must be on sys.path. Returns the module with predict_spread() and GRID.
    """
    sys.path.insert(0, str(ROOT / "lstm" / "src"))
    import predict as lstm_predict  # type: ignore
    return lstm_predict


def load_cnn():
    """
    The CNN code uses package imports (from src import config), so the cnn/
    folder must be on sys.path. Returns the module with detect_fire().
    """
    sys.path.insert(0, str(ROOT / "cnn"))
    from src import predict as cnn_predict  # type: ignore
    return cnn_predict