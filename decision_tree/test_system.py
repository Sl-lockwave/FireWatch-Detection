"""
test_system.py - Tests automatiques du module 3 (sans GPU, sans pytest).

Usage :  python decision_tree/test_system.py
Prerequis : generate_data.py puis train_tree.py deja lances.
"""
import sys
import traceback

import numpy as np
import pandas as pd

import alert_core as core
import pipeline

_results = []


def test(name):
    def deco(fn):
        try:
            fn()
            _results.append((name, True, ""))
        except Exception:
            _results.append((name, False, traceback.format_exc(limit=2)))
        return fn
    return deco


# ---------------------------------------------------------------- regles
@test("regle : pas de feu + meteo calme -> faible")
def _():
    assert core.rule_alert(0.05, 10, 80) == "faible"


@test("regle : pas de feu + vent fort + air sec -> modere")
def _():
    assert core.rule_alert(0.10, 45, 25) == "modéré"


@test("regle : feu, vent Low, humidite High -> modere")
def _():
    assert core.rule_alert(0.98, 10, 80) == "modéré"


@test("regle : feu, vent Low, humidite Low -> eleve")
def _():
    assert core.rule_alert(0.98, 10, 25) == "élevé"


@test("regle : feu, vent Medium, humidite Medium -> eleve")
def _():
    assert core.rule_alert(0.98, 25, 50) == "élevé"


@test("regle : feu, vent High, humidite Low -> critique")
def _():
    assert core.rule_alert(0.99, 45, 25) == "critique"


@test("regle : detection faible (P<0.7) jamais au-dessus de modere")
def _():
    assert core.rule_alert(0.60, 45, 25) == "modéré"


@test("regle : seuils exacts (P=0.5 est un feu, P=0.499 non)")
def _():
    assert core.rule_alert(0.5, 45, 25) == "modéré"   # feu faible -> modere
    assert core.rule_alert(0.499, 10, 80) == "faible"


@test("regle : plus de vent ne baisse jamais l'alerte")
def _():
    for p in (0.8, 0.95):
        for h in (25, 50, 80):
            lv = [core.LEVELS.index(core.rule_alert(p, w, h)) for w in (5, 15, 25, 35, 45, 60)]
            assert lv == sorted(lv), (p, h, lv)


@test("regle : air plus sec ne baisse jamais l'alerte")
def _():
    for p in (0.8, 0.95):
        for w in (10, 25, 45):
            lv = [core.LEVELS.index(core.rule_alert(p, w, h)) for h in (90, 60, 40, 25, 10)]
            assert lv == sorted(lv), (p, w, lv)


# ---------------------------------------------------------------- conversions VLM
@test("VLM : conversion des niveaux en nombres (10/25/45 et 25/50/80)")
def _():
    assert core.WIND_KMH == {"Low": 10, "Medium": 25, "High": 45}
    assert core.HUMIDITY_PCT == {"Low": 25, "Medium": 50, "High": 80}


@test("VLM : image inconnue / fichier absent -> valeurs valides (fallback)")
def _():
    w = core.get_weather("fichier_qui_nexiste_pas.jpg")
    assert w["wind_kmh"] in core.WIND_KMH.values()
    assert w["humidity_pct"] in core.HUMIDITY_PCT.values()


# ---------------------------------------------------------------- arbre
@test("arbre : fichier alert_tree.joblib present")
def _():
    assert core.TREE_PATH.exists(), "lance train_tree.py"


@test("arbre : coherent avec les regles sur 1000 scenarios inedits (>= 95 %)")
def _():
    rng = np.random.default_rng(123)
    ok = 0
    n = 1000
    for _i in range(n):
        p, w, h = rng.uniform(0, 1), rng.uniform(0, 60), rng.uniform(10, 95)
        ok += pipeline.decide_alert(p, w, h)["niveau"] == core.rule_alert(p, w, h)
    assert ok / n >= 0.95, f"seulement {ok / n:.1%}"


@test("arbre : les 4 combinaisons du VLM donnent le bon niveau")
def _():
    cases = [((0.98, 10, 80), "modéré"), ((0.98, 10, 25), "élevé"),
            ((0.98, 25, 50), "élevé"), ((0.99, 45, 25), "critique")]
    for (p, w, h), expected in cases:
        got = pipeline.decide_alert(p, w, h)["niveau"]
        assert got == expected, ((p, w, h), got, expected)


@test("arbre : pas de feu -> jamais d'alerte elevee ou critique")
def _():
    for w in (10, 25, 45):
        for h in (25, 50, 80):
            assert pipeline.decide_alert(0.03, w, h)["niveau"] in ("faible", "modéré")


@test("arbre : detection faible (P=0.6) -> jamais critique")
def _():
    assert pipeline.decide_alert(0.6, 45, 25)["niveau"] != "critique"


@test("arbre : la sortie contient niveau, action et entrees")
def _():
    r = pipeline.decide_alert(0.9, 25, 50)
    assert r["niveau"] in core.LEVELS and r["action"] and "entrees" in r


# ---------------------------------------------------------------- pipeline complet (CNN et VLM simules)
@test("pipeline : deux images -> alerte (CNN et VLM simules)")
def _():
    old_cnn, old_w = pipeline.load_cnn, pipeline.get_weather
    try:
        pipeline.load_cnn = lambda: (lambda path: {"label": "wildfire", "fire_probability": 0.99})
        pipeline.get_weather = lambda photo, allow_model=False: {
            "wind_kmh": 45, "humidity_pct": 25, "fallback": False, "source": "cache"}
        r = pipeline.run_pipeline("sat.png", "photo.jpg")
        assert r["niveau"] == "critique"
        assert r["cnn"]["label"] == "wildfire" and r["meteo"]["wind_kmh"] == 45
    finally:
        pipeline.load_cnn, pipeline.get_weather = old_cnn, old_w


@test("pipeline : VLM en fallback (Medium/Medium) -> alerte valide quand meme")
def _():
    old_cnn, old_w = pipeline.load_cnn, pipeline.get_weather
    try:
        pipeline.load_cnn = lambda: (lambda path: {"label": "wildfire", "fire_probability": 0.97})
        pipeline.get_weather = lambda photo, allow_model=False: {
            "wind_kmh": 25, "humidity_pct": 50, "fallback": True, "source": "fallback"}
        r = pipeline.run_pipeline("sat.png", "inconnue.jpg")
        assert r["niveau"] in core.LEVELS and r["meteo"]["fallback"] is True
    finally:
        pipeline.load_cnn, pipeline.get_weather = old_cnn, old_w


@test("donnees : scenarios.csv contient les 4 niveaux et les 3 variables")
def _():
    df = pd.read_csv(core.SCENARIOS_CSV)
    assert list(df.columns[:3]) == core.FEATURES
    assert set(df["alert"]) == set(core.LEVELS)


@test("run_from_results : sorties CNN + VLM (niveaux) -> alerte")
def _():
    r = pipeline.run_from_results({"label": "wildfire", "fire_probability": 0.99},
                                {"wind_speed": "High", "humidity": "Low"})
    assert r["niveau"] == "critique"


@test("run_from_results : sorties du VLM deja en nombres")
def _():
    r = pipeline.run_from_results({"fire_probability": 0.98},
                                {"wind_kmh": 10, "humidity_pct": 80})
    assert r["niveau"] == "modéré"


if __name__ == "__main__":
    for name, ok, err in _results:
        print(("  OK   " if ok else "  FAIL ") + name)
        if not ok:
            print(err)
    passed = sum(ok for _, ok, _ in _results)
    print(f"\n{passed}/{len(_results)} tests réussis")
    sys.exit(0 if passed == len(_results) else 1)