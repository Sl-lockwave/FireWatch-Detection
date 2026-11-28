"""
alert_core.py - Module 3 (Decision Tree) : coeur du systeme.

Entrees de l'arbre (3 variables) :
    fire_probability   <- CNN  (P(feu) de l'image satellite)
    wind_speed_kmh     <- VLM  (Low/Medium/High -> 10 / 25 / 45 km/h)
    humidity_percent   <- VLM  (Low/Medium/High -> 25 / 50 / 80 %)

Sortie : niveau d'alerte  faible | modere | eleve | critique
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent          # racine du depot
MODULE_DIR = Path(__file__).resolve().parent
DATA_DIR = MODULE_DIR / "data"
OUTPUT_DIR = MODULE_DIR / "outputs"
TREE_PATH = OUTPUT_DIR / "alert_tree.joblib"
SCENARIOS_CSV = DATA_DIR / "scenarios.csv"
VLM_CACHE_CSV = ROOT / "vlm" / "outputs" / "vlm_predictions.csv"

# ----------------------------------------------------------------------------
# Niveaux, actions, variables
# ----------------------------------------------------------------------------
LEVELS = ["faible", "modéré", "élevé", "critique"]

ACTIONS = {
    "faible": "Surveillance normale, aucune action immédiate.",
    "modéré": "Renforcer la surveillance et prévenir les équipes de terrain.",
    "élevé": "Envoyer les équipes de lutte et préparer l'évacuation des zones proches.",
    "critique": "Déclencher l'évacuation immédiate et mobiliser tous les moyens.",
}

FEATURES = ["fire_probability", "wind_speed_kmh", "humidity_percent"]

# Conversion des niveaux du VLM en nombres (identique a vlm/README.md) ex :
# Si le VLM retourne High pour le vent, la vitesse convertie est de 45 km/h.
# Si le VLM retourne Low pour l'humidité, la valeur convertie est de 25 %.
WIND_KMH = {"Low": 10, "Medium": 25, "High": 45}
HUMIDITY_PCT = {"Low": 25, "Medium": 50, "High": 80}

# ----------------------------------------------------------------------------
# Seuils des regles expertes (choisis a la main, a valider avec des experts)
# ----------------------------------------------------------------------------
P_FIRE = 0.5          # en dessous : pas de feu detecte
P_CONFIRMED = 0.7     # en dessous : detection faible -> jamais au-dela de "modere"
P_STRONG = 0.9        # au-dessus : detection tres sure (+1 point)
WIND_DANGER = 20      # km/h : vent dangereux (+1 point)
WIND_EXTREME = 40     # km/h : vent extreme (+2 points)
HUMIDITY_DANGER = 30  # % : air sec (+1 point)

#fonction calcule un score de danger.
def alert_score(p, wind, humidity):
    """Score de danger d'un feu detecte (0 a 4)."""
    score = 1 if p >= P_STRONG else 0
    if wind >= WIND_EXTREME:
        score += 2
    elif wind >= WIND_DANGER:
        score += 1
    if humidity <= HUMIDITY_DANGER:
        score += 1
    return score

#fonction calcule un score de danger.
def rule_alert(p, wind, humidity):
    """Regles expertes : renvoie le niveau d'alerte (sert a etiqueter les scenarios)."""
    if p < P_FIRE:
        # pas de feu : modere seulement si la meteo est tres dangereuse
        if wind >= WIND_DANGER and humidity <= HUMIDITY_DANGER:
            return "modéré"
        return "faible"

    score = alert_score(p, wind, humidity)
    if score <= 1:
        level = "modéré"
    elif score == 2:
        level = "élevé"
    else:
        level = "critique"

    # un feu mal confirme ne declenche jamais d'evacuation
    if p < P_CONFIRMED and LEVELS.index(level) > LEVELS.index("modéré"):
        level = "modéré"
    return level


# ----------------------------------------------------------------------------
# Chargement des modules des autres membres
# ----------------------------------------------------------------------------
def load_cnn():
    """Renvoie detect_fire(image_path) -> {'label', 'fire_probability'}."""
    cnn_dir = str(ROOT / "cnn")
    if cnn_dir not in sys.path:
        sys.path.insert(0, cnn_dir)
    from src.predict import detect_fire  # module du membre 1
    return detect_fire


def load_vlm():
    """Renvoie (estimate_weather, weather_to_numeric) du module VLM (membre 2)."""
    vlm_src = str(ROOT / "vlm" / "src")
    if vlm_src not in sys.path:
        sys.path.append(vlm_src)
    from vlm_module import estimate_weather, weather_to_numeric  # module du membre 2
    return estimate_weather, weather_to_numeric


def get_weather(photo_path, allow_model=False):
    """Photo au sol -> {'wind_kmh', 'humidity_pct', 'fallback', 'source'}.

    Sur un portable sans GPU, on lit le CSV precalcule (allow_model=False).
    Ne leve jamais d'exception : en cas de probleme, on renvoie Medium/Medium.
    """
    try:
        estimate_weather, weather_to_numeric = load_vlm()
        r = estimate_weather(str(photo_path),
                            cache_csv=str(VLM_CACHE_CSV),
                            allow_model=allow_model)
        w = weather_to_numeric(r)
        w["source"] = r.get("source", "cache")
        return w
    except Exception as e:  # filet de securite : l'arbre doit toujours avoir une entree
        return {"wind_kmh": WIND_KMH["Medium"],
                "humidity_pct": HUMIDITY_PCT["Medium"],
                "fallback": True,
                "source": f"fallback ({type(e).__name__})"}