# FireWatch-AI — Test interface

A simple interface to test the 3 models of the project. Choose a model in the sidebar, then test it:

| Model | Input | Output |
|---|---|---|
| **CNN** (fire detection) | a Sentinel-2 false-colour image (upload, example or random test image) and the model (EfficientNet-B0 or Baseline CNN) | fire / no fire and the fire probability |
| **LSTM** (fire spread) | a starting fire (position, size) and the weather (wind, direction, humidity) | the fire grid at each next step and the burning area |
| **Decision Tree** (alert level) | fire probability, burning area now and at t+3, wind, humidity, temperature | the alert level and the action to take |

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
- LSTM: `lstm/outputs/lstm_model.pt`
- Decision Tree: `decision_tree/outputs/alert_tree.joblib`

If a model is missing or fails, its page shows an error message and the other pages keep working.
