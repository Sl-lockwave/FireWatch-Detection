# FireWatch-AI — Test interface

A simple interface to test the 3 models of the project. Choose a model in the sidebar, then test it:

| Model | Input | Output |
|---|---|---|
| **CNN** (fire detection) | a Sentinel-2 false-colour image (upload, example or random test image) and the model (EfficientNet-B0 or Baseline CNN) | fire / no fire and the fire probability |
| **VLM** (weather from a photo) | a **ground-level photo** of the scene, with the smoke plume visible (not a satellite image) | wind speed and air humidity (Low / Medium / High), and their numeric values |
| **Decision Tree** (alert level) | `fire_probability`, `wind_speed_kmh`, `humidity_percent` | the alert level and the action to take |

## Run

From the project root, with the virtual environment activated:

```bash
pip install -r requirements.txt
streamlit run app/app.py
```

The interface opens in the browser at <http://localhost:8501>.

## Needed files

- CNN: `cnn/models/best_efficientnet_b0.pt` (in Git) and, optionally, `cnn/models/best_baseline.pt`. The "Random test image" option needs the dataset in `cnn/data/test/`.
- Example images: `app/examples/`, 3 test chips of the California Sentinel-2 Active-Fire dataset (Zenodo record 22713948, CC BY 4.0), from fires never seen during training.
- VLM: `vlm/outputs/vlm_predictions.csv`. LLaVA-1.5-7B needs a GPU with about 16 GB. Without a GPU, the interface uses the answers precomputed for the 1,000 analysed photos (matched by file name); any other photo gets the default value Medium / Medium, and the page says so.
- Ground-level photos for the "Example photo" and "Random photo" modes of the VLM: the 1,000 photos analysed by the VLM, downloaded once from the Kaggle dataset `kutaykutlu/forest-fire` (about 15 min, one photo at a time) with:

  ```bash
  python app/download_ground_photos.py
  ```

  They are saved in `vlm/data/analysed/`, which is not on GitHub: the licence of these photos is unknown.
- Decision Tree: `decision_tree/outputs/alert_tree.joblib`

If a model is missing or fails, its page shows an error message and the other pages keep working.
