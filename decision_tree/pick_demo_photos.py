"""
pick_demo_photos.py - Choisit une photo de demo par combinaison (vent, humidite)
parmi les 1000 images deja traitees par le VLM (vlm/outputs/vlm_predictions.csv).

Usage :  python decision_tree/pick_demo_photos.py
Puis telecharge ces images depuis Kaggle (kutaykutlu/forest-fire) et mets-les
dans decision_tree/demo_images/ avec les noms attendus par demo.py.
"""
import pandas as pd

from alert_core import VLM_CACHE_CSV

df = pd.read_csv(VLM_CACHE_CSV)
cols = {c.lower(): c for c in df.columns}
name_col = cols.get("image_name") or df.columns[0]
wind_col = next(c for c in df.columns if "wind" in c.lower())
hum_col = next(c for c in df.columns if "humid" in c.lower())

wanted = {("Low", "High"): "photo_low_high.jpg",
          ("Medium", "Medium"): "photo_medium_medium.jpg",
          ("High", "Low"): "photo_high_low.jpg",
          ("Low", "Low"): "photo_low_low.jpg"}

print(f"Colonnes utilisees : {name_col}, {wind_col}, {hum_col}\n")
for (wind, hum), target in wanted.items():
    sub = df[(df[wind_col] == wind) & (df[hum_col] == hum)]
    if sub.empty:
        print(f"({wind}, {hum}) : aucune image")
        continue
    print(f"({wind:6}, {hum:6}) -> {sub.iloc[0][name_col]}   (a renommer en {target})")