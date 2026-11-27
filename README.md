# FireWatch-AI — Autonomous Forest Fire Surveillance & Containment

This 3-member project detects forest fires early, estimates weather conditions from ground-level imagery, and triggers evacuation alerts.

| Module | Technique | Role | Owner |
|---|---|---|---|
| **1. Detection** | **CNN** (binary classification) | Is there a fire in this satellite image? | OUALI Ahmed Yacine |
| **2. Weather estimation** | **VLM** (LLaVA-1.5-7B, few-shot ICL) | What are the wind speed and air humidity from a ground-level photo? | TOUDJI Yousra |
| **3. Alert decision** | **Decision Tree** | Which alert level should be triggered? | BOUNOUA Serine |

```
Satellite image    ──► [CNN] ──► fire / no fire ──────────\
                                                           +──► [Decision Tree] ──► Alert level
Ground-level photo ──► [VLM] ──► wind / humidity levels ──/
```

---

## Module 1/3 — CNN Fire Detection on Satellite Imagery

*Owner: OUALI Ahmed Yacine* · full documentation: [cnn/README.md](cnn/README.md)

### 🎯 Objective

- **Input:** a Sentinel-2 satellite image.
- **Output:** **fire** or **no fire** (`wildfire` / `nowildfire`), with the probability `P(fire)`.

### 📦 Dataset

**California Sentinel-2 Active-Fire Dataset** (v1.0, CC BY 4.0) — Zenodo: <https://zenodo.org/records/22713948>

- 2,148 Sentinel-2 images of **25 California wildfires** (2020–2026), 512 × 512 px at 20 m per pixel
- **False colour** (SWIR2, SWIR1, NIR): active fire appears bright orange / red
- A mask of the burning pixels for each image, and 233 test images re-labelled by hand by an analyst
- **Split by fire**: 18 fires for training, 3 for validation, 4 for test, so the test fires are never seen during training

From the `cnn/` folder:

```bash
python -m src.download_dataset
```

The script downloads the archive (937 MB, md5 checked), converts each mask into a label (`wildfire` if the image contains burning pixels, otherwise `nowildfire`), cleans the labels and builds `cnn/data/{train,valid,test}/{wildfire,nowildfire}/`.

### 🧹 Cleaning

| Check | Result |
|---|---|
| Corrupted images / exact duplicates | 0 / 0 |
| Masks consistent with the dataset's summary table | 2,148 / 2,148 |
| Automatic fire labels confirmed by the analyst | 38 % for fires < 10 px, 60 % for 10–99 px, 95 % for ≥ 100 px |

- Images with **1 to 9 fire pixels are removed** (unreliable labels): −151 in train / valid, −20 in test.
- On the test set, the **analyst's hand labels replace the automatic labels** (24 corrections).
- Every decision is logged in [`cnn/results/dataset_cleaning.csv`](cnn/results/dataset_cleaning.csv).

| Set | wildfire | nowildfire | Total |
|---|---|---|---|
| train | 419 | 922 | 1,341 |
| valid | 115 | 109 | 224 |
| test | 114 | 298 | 412 |

### 🧠 Model

Two approaches are compared:

1. **Baseline CNN** built from scratch: 4 × (Conv → BatchNorm → ReLU → MaxPool) + Dropout + FC.
2. **Transfer learning**: **EfficientNet-B0** pre-trained on ImageNet, fine-tuned for 2 classes.

| Setting | Baseline CNN | EfficientNet-B0 |
|---|---|---|
| Input size | 384 × 384 | 384 × 384 |
| Augmentation | flips, rotation, colour jitter | flips, rotation, colour jitter |
| Loss | Binary Cross-Entropy, fire class weighted × 2.2 | Binary Cross-Entropy, fire class weighted × 2.2 |
| Optimizer | AdamW, lr = 1e-3 | AdamW, lr = 3e-4 |
| Scheduler | Cosine annealing | Cosine annealing |
| Epochs | 6 (early stopping) | 8 |
| Batch size | 16 | 16 |
| Parameters | 0.39 M | 4.01 M |

Both models were trained on CPU (AMD Ryzen 7 PRO 4750U, no GPU). The best epoch is selected on the validation F1 score.

### 📊 Results

Test set: 412 images from 4 fires never seen during training (114 `wildfire`, 298 `nowildfire`), decision threshold 0.5.

| Model | Accuracy | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|
| Baseline CNN | 76.70 % | 55.42 % | 80.70 % | 0.657 | 0.8767 |
| **EfficientNet-B0** | **93.20 %** | **85.25 %** | **91.23 %** | **0.881** | **0.9821** |

On the 233 test images labelled by hand by the analyst, EfficientNet-B0 reaches 93.13 % accuracy and **94.55 % recall** (52 of 55 fires detected).

> In fire detection, **recall** is the priority metric: a missed fire costs far more than a false alarm. EfficientNet-B0 misses 10 of the 114 test fires, against 22 for the baseline, and raises 18 false alarms against 74, so it is the model used by the rest of the pipeline.

| Training curves | Confusion matrix | ROC curve |
|---|---|---|
| ![](cnn/results/training_curves_efficientnet_b0.png) | ![](cnn/results/confusion_matrix_efficientnet_b0.png) | ![](cnn/results/roc_curve_efficientnet_b0.png) |

#### Grad-CAM (explanation of the decisions)

Grad-CAM is not an output of the module. It shows which regions of the image drove the "fire" prediction: on fire images, the highlighted areas are on the active fires.

![Grad-CAM examples](cnn/results/gradcam_examples.png)

#### ⚠️ Limitations

- All images are Sentinel-2 false colour over California: other sensors, colours or regions are outside the training data.
- The training labels come from an automatic infrared rule, even after cleaning.
- Small dataset (1,341 training images, 18 fires); the test set covers 4 fires.
- Most false alarms are recent burn scars or bright clouds, which also look bright in the infrared.

---

## Module 2/3 — Wind & Humidity Estimation with a VLM

*Owner: TOUDJI Yousra* · full documentation: [vlm/README.md](vlm/README.md)

### 🎯 Objective

- **Input:** **one ground-level photo** of a wildfire scene with a visible smoke plume.
- **Output:** an estimate of **wind speed** and **air humidity** as three levels (`Low`, `Medium`, `High`), converted to numeric values (`wind_kmh`, `humidity_pct`) and passed to the Decision Tree together with the CNN output.

> The outputs are **visual estimates (pseudo-labels), not measurements.** The dataset has no weather ground truth, so they could not be evaluated quantitatively. See [Limitations](#️-limitations-1).

Because the CNN only works on Sentinel-2 false-colour satellite images and the VLM only makes sense on a ground-level photo with a visible smoke plume, each scenario takes **two inputs**, one for each module.

### 📦 Dataset

**Forest Fire Dataset** on Kaggle: `kutaykutlu/forest-fire`

- 1,000 ground-level images sampled from the dataset (the images themselves are not stored in the repository due to size; `image_name` in the output CSVs identifies the exact subset used).
- Contains **no weather ground truth** (no wind speed or humidity labels).
- 200 of the 1,000 images are close-ups of flames rather than full smoke plumes.

### 🧠 Model & Approach

- **Model:** `llava-hf/llava-1.5-7b-hf` (LLaVA-1.5-7B), run in `float16` with no quantization (~14 GB VRAM; tested on a 16 GB Kaggle T4 GPU).
- **Preprocessing:** RGB conversion and resizing to 512 × 512 (Lanczos).
- **Prompting (Few-Shot ICL):** five written in-context examples, an instruction to always provide a best estimate, and a pre-filled JSON response prefix (`{"wind_speed": "`) so the model is constrained to continue with a valid level.
- **Decoding:** greedy (`do_sample=False`), 25 new tokens for deterministic outputs; levels are extracted via a regex accepting only `Low`, `Medium`, or `High`.

#### Mapping levels to numbers

<!-- TODO: check these values against the weather ranges used to train the decision tree -->

| Level | Wind speed (km/h) | Humidity (%) |
|---|---|---|
| Low | 10 | 25 |
| Medium | 25 | 50 |
| High | 45 | 80 |

These are conventions chosen by the team, not physical measurements.

### ▶️ How to run

Run from the **repository root**:

```bash
pip install -r vlm/requirements.txt   # only needed to run LLaVA on GPU; use a separate environment from the app
```

The Groq teacher experiment in `vlm/src/data.ipynb` requires `GROQ_API_KEY` set as an environment variable (**never hardcode keys in the code**).

| File | Role |
|---|---|
| `vlm/src/vlm_module.py` | The module used by the app (`estimate_weather`, `weather_to_numeric`) |
| `vlm/src/data.ipynb` | Experiments: sampling, teacher run, prompts, tests |
| `vlm/outputs/vlm_predictions.csv` | Final precomputed results for the 1,000 images |
| `vlm/outputs/vlm_predictions_first_prompt.csv` | First prompt results (869 parse errors), kept for the report |
| `vlm/outputs/vlm_sensitivity_100.csv` | Sensitivity test asking wind and humidity separately (100 images) |
| `vlm/outputs/teacher_descriptions.csv` | 59 descriptions from the abandoned Groq teacher experiment |
| `vlm/outputs/dataset_exploration.png` | Dataset exploration figure for the report |

#### Interface with the other modules

```python
import sys
sys.path.append("vlm/src")
from vlm_module import estimate_weather, weather_to_numeric

# Laptop / demo (no GPU): read the precomputed answer
r = estimate_weather("some_image.jpg",
                     cache_csv="vlm/outputs/vlm_predictions.csv",
                     allow_model=False)

# GPU machine (Kaggle, Colab): run the model on any image
r = estimate_weather("some_image.jpg")

print(r)                      # {'wind_speed': 'Low', 'humidity': 'High', 'fallback': False, 'source': 'cache'}
print(weather_to_numeric(r))  # {'wind_kmh': 10, 'humidity_pct': 80, 'fallback': False}
```

`estimate_weather` tries, in order:

1. **Precomputed CSV** (matched by filename; works on any machine without a GPU),
2. **LLaVA model** (only if a GPU is detected),
3. **Fallback:** `Medium` / `Medium` with `fallback=True`.

It never raises an exception and never returns a missing value, guaranteeing a valid input for the Decision Tree (`source` indicates `cache`, `model`, or `fallback`). **Note:** The cache only covers the 1,000 images in the CSV; demo images on CPU must come from that set, otherwise the fallback is returned.

### 📊 Results

Evaluated on 1,000 images with **0 parse errors**:

| Variable | Low | Medium | High |
|---|---|---|---|
| Wind speed | 680 | 256 | 64 |
| Humidity | 337 | 256 | 407 |

**Joint distribution (Wind \ Humidity):**

| Wind \ Humidity | Low | Medium | High |
|---|---|---|---|
| **Low** | 273 | 0 | 407 |
| **Medium** | 0 | 256 | 0 |
| **High** | 64 | 0 | 0 |

**Verification checks:** `estimate_weather` reproduces saved results (20 / 20 identical images, 5 per combination), and missing or corrupted files cleanly return the fallback.

### ⚠️ Limitations

- **No ground truth:** no quantitative evaluation is possible.
- **Template copying:** only 4 of the 9 combinations occur and each matches a prompt example (medium wind always comes with medium humidity, high wind with low humidity).
- **Prompt dependence:** asking the two questions separately (100 images, `vlm_sensitivity_100.csv`) changes the humidity distribution completely (`High` disappears). Humidity mostly reflects the prompt, not the image.
- **Close-ups:** 200 of the 1,000 images are close-ups of flames, from which wind and humidity cannot be inferred.
- **Resizing** to 512 × 512 changes the aspect ratio and may distort the plume tilt.
- **Non-reproducible sample:** the 1,000 images were drawn without a fixed seed (`build_sample` in `vlm_module.py` uses seed 42, which would draw a different set).
- **Teacher experiment:** only 59 of 200 Groq descriptions were obtained (daily token limit), so it was abandoned.

*(The full methodology across seven tested approaches is detailed in the project report, VLM chapter.)*

---

## Module 3/3 — Alert Decision with a Decision Tree

*Owner: BOUNOUA Serine*


### 🎯 Objective

- **Collect** the results of the CNN (fire probability and fire mask) and of the LSTM (predicted spread), together with the weather.
- **Decide** the alert level: **faible**, **modéré**, **élevé** or **critique**.
- **Combine** the three models in one pipeline and run the final demonstration.

### 📦 Data

No dataset contains alert levels, so the training table is **generated** by `decision_tree/generate_data.py`. Each row is one scenario:

- a **fire mask** like the CNN output (random blobs of 136 to 819 burning cells out of 1,024, the range measured in the CNN module), or no fire at all (20 % of the scenarios);
- **weather** (wind speed, humidity, temperature) drawn in the range of the Algerian Forest Fires dataset;
- the **spread predicted by the real LSTM** (`predict_spread`, 3 steps);
- the **alert level**, given by the expert rules below.

3,000 scenarios are generated by default (`decision_tree/data/scenarios.csv`, not tracked by Git).

| Feature | Source |
|---|---|
| `fire_probability` | CNN: P(fire) of the image |
| `burning_now` | CNN mask: fraction of the 32 × 32 grid burning now |
| `burning_t3` | LSTM: fraction of the grid burning at t+3 |
| `spread_gain` | LSTM: extra burning area between now and t+3 |
| `wind_speed_kmh`, `humidity_percent`, `temperature_c` | weather |

#### Alert rules (used to label the scenarios)

| Case | Rule |
|---|---|
| No fire detected (P < 0.5) | `faible`, or `modéré` if at least 2 weather conditions are dangerous |
| Fire detected | score = size at t+3 (0–2) + spread gain (0–2) + weather (0–3) |

- Size at t+3: ≥ 60 % of the grid → 2 points, ≥ 35 % → 1 point.
- Spread gain: ≥ 15 % of the grid → 2 points, ≥ 5 % → 1 point.
- Weather: wind ≥ 20 km/h, humidity ≤ 30 %, temperature ≥ 35 °C → 1 point each.
- Score 0–1 → `modéré`, 2–3 → `élevé`, 4 or more → `critique`.
- A weak detection (P < 0.7) never goes above `modéré`: the fire must be confirmed before an evacuation.

### 🧠 Model

A **Decision Tree** from scikit-learn, chosen because its rules can be read, checked and explained to a decision maker.

| Setting | Value |
|---|---|
| Classifier | `DecisionTreeClassifier` |
| Max depth | 9 |
| Min samples per leaf | 15 |
| Class weights | balanced |
| Split | 80 % train / 20 % test, stratified, plus 5-fold cross-validation |

### ▶️ How to run

From the project root:

```bash
python decision_tree/generate_data.py   # build the scenarios with the real LSTM
python decision_tree/train_tree.py      # train -> outputs/alert_tree.joblib, tree_rules.txt, plots
python decision_tree/demo.py            # final demo: 4 scenarios -> outputs/demo_scenarios.png
python decision_tree/test_system.py     # 21 automated tests of the complete system
python decision_tree/pipeline.py --image path/to/tile.jpg --wind 22 --wind-dir 90 --humidity 25 --temp 36
```

The pipeline needs the trained CNN weights (`cnn/models/best_efficientnet_b0.pt`).

| File | Role |
|---|---|
| `decision_tree/alert_core.py` | Features, alert rules and thresholds, loaders for the CNN and LSTM |
| `decision_tree/generate_data.py` | Builds the training scenarios |
| `decision_tree/train_tree.py` | Trains and evaluates the tree |
| `decision_tree/pipeline.py` | Image + weather → CNN → LSTM → tree → alert |
| `decision_tree/demo.py` | Final demonstration (4 scenarios, summary table and figure) |
| `decision_tree/extract_demo_images.py` | Extracts the 2 demo images from `cnn/results/gradcam_examples.png` |
| `decision_tree/test_system.py` | Automated tests of the complete system |

#### Interface

```python
from pipeline import run_pipeline

result = run_pipeline("tile.jpg", wind_speed_kmh=22, wind_dir_deg=90,
                      humidity_percent=25, temperature_c=36)
result["niveau"]   # "faible" | "modéré" | "élevé" | "critique"
result["action"]   # recommended action
```

### 📊 Results

Trained on 2,400 scenarios and tested on 600 unseen ones (same fire-size and weather ranges as the training data).

| Metric | Value |
|---|---|
| Test accuracy | 94.0 % |
| 5-fold cross-validation | 94.7 % (± 0.8) |

Figures: `decision_tree/outputs/decision_tree.png` (the tree), `confusion_matrix_tree.png`, and `tree_rules.txt` (the rules as text).

| Decision tree | Confusion matrix |
|---|---|
| ![](decision_tree/outputs/decision_tree.png) | ![](decision_tree/outputs/confusion_matrix_tree.png) |

#### Demonstration

![Demo scenarios](decision_tree/outputs/demo_scenarios.png)

### ⚠️ Limitations

- The alert levels come from **expert rules**, not from real evacuation decisions, so the tree's accuracy measures how well it reproduces these rules.
- The thresholds (wind, humidity, temperature, burning area) are chosen by hand and should be validated with fire-fighting experts.
- The LSTM was trained on simulated fires that start from 1 to 3 cells, while the CNN masks cover 136 to 819 cells, so the predicted spread on such large masks is an extrapolation.
- The inputs inherit the limitations of the other modules: coarse Grad-CAM mask, simulated spread, wind direction not available in the real dataset.

---

## 🛠️ Tech stack

Python 3.10+ · PyTorch · torchvision · timm · OpenCV · scikit-learn · Matplotlib · Grad-CAM

---

## 👥 Team

- **OUALI Ahmed Yacine** — CNN detection
- **TOUDJI Yousra** — VLM weather estimation
- **BOUNOUA Serine** — Decision Tree alerts