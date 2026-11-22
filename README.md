# FireWatch-AI — Autonomous Forest Fire Surveillance & Containment

This 3-member project detects forest fires early, models how they spread, and triggers evacuation alerts.

| Module | Technique | Role | Owner |
|---|---|---|---|
| **1. Detection** | **CNN** (classification + Grad-CAM localisation) | Is there a fire in this satellite tile, and where? | OUALI Ahmed Yacine |
| **2. Spread modelling** | **RNN / LSTM** | How will the fire spread given wind and humidity? | TOUDJI Yousra |
| **3. Alert decision** | **Decision Tree** | Which alert level should be triggered? | BOUNOUA Serine |

```
Satellite image ──► [CNN] ──► P(fire) + heatmap ──► [LSTM] ──► predicted spread ──► [Decision Tree] ──► Alert level
```

---

## Module 1/3 — CNN Fire Detection on Satellite Imagery

*Owner: OUALI Ahmed Yacine*

### 🎯 Objective

- **Detect** a wildfire in a satellite image (binary classification: `wildfire` / `nowildfire`).
- **Localise** the fire area with **Grad-CAM**. This gives weakly-supervised segmentation, because the dataset has no pixel masks.
- **Export** a fire probability and a binary fire mask that the LSTM module uses as its starting state.

### 📦 Dataset

**Wildfire Prediction Dataset (Satellite Images)** on Kaggle  
<https://www.kaggle.com/datasets/abdelghaniaaba/wildfire-prediction-dataset>

- About 42,850 RGB images, 350×350 px, from Québec, Canada
- 2 classes: `wildfire`, `nowildfire`
- Already split into `train/`, `valid/` and `test/`

#### Download

From the `cnn/` folder (no Kaggle API key needed):

```bash
python -m src.download_dataset
```

Expected structure:

```
cnn/data/
├── train/{wildfire,nowildfire}/   30,249 images
├── valid/{wildfire,nowildfire}/    6,300 images
└── test/{wildfire,nowildfire}/     6,299 images
```

> ⚠️ 2 images in the dataset are corrupted. Run `python -m src.clean_dataset` to remove them before training.

### 🧠 Model

Two approaches are compared:

1. **Baseline CNN** built from scratch: 4 × (Conv → BatchNorm → ReLU → MaxPool) + Dropout + FC.
2. **Transfer learning**: **EfficientNet-B0** pre-trained on ImageNet, fine-tuned for 2 classes.

| Setting | Baseline CNN | EfficientNet-B0 |
|---|---|---|
| Input size | 128 × 128 | 128 × 128 |
| Augmentation | flips, rotation, colour jitter | flips, rotation, colour jitter |
| Loss | Binary Cross-Entropy | Binary Cross-Entropy |
| Optimizer | AdamW, lr = 1e-3 | AdamW, lr = 3e-4 |
| Scheduler | Cosine annealing | Cosine annealing |
| Epochs | 8 | 4 |
| Batch size | 32 | 32 |
| Parameters | ~0.4 M | ~4 M |

Both models were trained on CPU (AMD Ryzen 7 PRO 4750U, no GPU). The input size was reduced from 224 to 128 px to keep training time reasonable (about 1h30 for the baseline and 2 to 3 hours for EfficientNet-B0). The best epoch is selected on the validation F1 score.

### 📊 Results

Test set: 6,299 images never seen during training (3,479 `wildfire`, 2,820 `nowildfire`), decision threshold 0.5.

| Model | Accuracy | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|
| Baseline CNN | 97.59 % | 98.37 % | 97.24 % | 0.978 | 0.9973 |
| **EfficientNet-B0** | **98.70 %** | **99.42 %** | **98.22 %** | **0.988** | **0.9993** |

> In fire detection, **recall** is the priority metric: a missed fire (false negative) costs far more than a false alarm. EfficientNet-B0 misses 62 of the 3,479 fire images, against 96 for the baseline, so it is the model used by the rest of the pipeline.

| Training curves | Confusion matrix | ROC curve |
|---|---|---|
| ![](cnn/results/training_curves_efficientnet_b0.png) | ![](cnn/results/confusion_matrix_efficientnet_b0.png) | ![](cnn/results/roc_curve_efficientnet_b0.png) |

#### Grad-CAM localisation

Grad-CAM shows which regions of the image drove the "fire" prediction. Thresholding the heatmap gives the fire mask sent to the LSTM (resized to 32 × 32). When no fire is detected, the mask is empty.

![Grad-CAM examples](cnn/results/gradcam_examples.png)

#### ⚠️ Limitations

- The `wildfire` images show **areas where wildfires occurred** (mostly forest), while most `nowildfire` images show urban areas. Part of what the model learns is therefore "forest vs. city", not active flames.
- The Grad-CAM mask is a **rough area**, not a precise fire perimeter.
- Images were resized to 128 px for CPU training; a GPU and 224 px inputs would likely improve the results further.

---

## Module 2/3 — Fire Spread Prediction with RNN / LSTM

*Owner: TOUDJI Yousra*

### 🎯 Objective

- **Take** the fire mask exported by the CNN module as the starting state.
- **Predict** how the fire spreads over the next time steps, according to **wind** and **humidity**.
- **Export** a sequence of predicted fire masks (t+1, t+2, t+3, …) that the Decision Tree module uses to choose the alert level.

### 📦 Dataset

**Algerian Forest Fires Dataset** On Kaggle: <https://www.kaggle.com/datasets/nitinchoudhary012/algerian-forest-fires-dataset>

- About 244 daily records from two regions of Algeria (Bejaia and Sidi Bel-Abbès), June to September 2012
- Real weather values: temperature, relative humidity (`RH`), wind speed (`Ws`), rain
- Fire Weather Index components (FFMC, DMC, DC, ISI, BUI, FWI) and a fire / not fire label

#### Why a simulation is needed

This dataset has **no spatial information** (no coordinates, no burned area, no fire maps over time), and the CNN dataset contains single images, not sequences. Neither can teach a model *how a fire moves*. So we **generate fire-spread sequences with a simulation**, and use the real weather of the Algerian dataset to drive it.

#### Fire-spread simulation (grid model)

- The terrain is a square grid. Each cell is either `0` (not burning) or `1` (burning).
- At each time step, every burning cell can ignite its 4 neighbours with a probability. A burning cell stays burning.
- **Wind** increases that probability in the wind direction and decreases it against the wind.
- **Humidity** decreases the probability everywhere.
- Each simulated fire starts from 1 to 3 burning cells and runs for a fixed number of steps.
- **Wind speed and humidity** come from randomly chosen real days of the Algerian dataset: wind strength = `Ws / max(Ws)`, humidity = `RH / 100 × 0.7`. The **wind direction** is not in the dataset, so it is drawn randomly.

| Setting | Value |
|---|---|
| Grid size | 32 × 32 |
| Steps per fire | 10 (11 pictures per fire) |
| Base spread chance | 0.25 |
| Humidity effect | 0.7 |
| Number of simulated fires | 2000 |

Generated data (`fire_data.npz`, not tracked by Git):

| Array | Shape | Meaning |
|---|---|---|
| `pictures` | (2000, 11, 32, 32) | The fire mask at each time step |
| `conditions` | (2000, 3) | Wind x, wind y, humidity |

### 🧠 Model

A **ConvLSTM** built with PyTorch. It reads 3 past fire masks together with the wind and humidity, and predicts the next mask.

- **Input:** 3 time steps × 4 channels × 32 × 32. The channels are the fire mask, and three constant maps filled with wind x, wind y and humidity.
- **ConvLSTM cell:** 16 hidden channels, 3 × 3 kernel.
- **Output layer:** 1 × 1 convolution giving one score per cell. A sigmoid turns the scores into ignition probabilities.
- **Parameters:** 11,601.
- **Data split:** 70% train / 15% validation / 15% test, **split by fire** to avoid data leakage (1400 / 300 / 300 fires).

| Setting | Value |
|---|---|
| Loss | Binary cross-entropy (with logits) |
| Optimizer | Adam, lr = 1e-3 |
| Epochs | 15 (the model with the best validation loss is kept) |
| Batch size | 32 |

### ▶️ How to run

```bash
cd lstm
python src/data_pipeline.py   # generate the simulated fires -> data/fire_data.npz
python src/train_lstm.py      # train -> outputs/lstm_model.pt and outputs/loss_curve.png
python src/evaluate.py        # test on unseen fires -> outputs/test_examples.png
python src/wind_test.py       # check that the model uses wind and humidity
python src/predict.py         # demo of the prediction function
```

| File | Role |
|---|---|
| `src/data_pipeline.py` | Loads and cleans the Algerian dataset, simulates the fires |
| `src/train_lstm.py` | Prepares the training examples and trains the model |
| `src/lstm_model.py` | The ConvLSTM cell and the full model |
| `src/evaluate.py` | Tests the model and compares it with a baseline |
| `src/wind_test.py` | Checks the effect of wind and humidity |
| `src/predict.py` | The function used by the other modules |

#### Interface with the other modules

```python
from predict import predict_spread

result = predict_spread(mask, wind_speed_kmh=20, wind_dir_deg=0, humidity_percent=45, steps=3)
```

- **`mask`** (from the CNN): a fire mask of any size, with 0/1 values (or probabilities, which are cut at 0.5). It is resized to 32 × 32.
- **`wind_dir_deg`**: direction the wind blows **toward**, with north up in the mask. 0 = right, 90 = down, 180 = left, 270 = up.
- **Returns** a dictionary:

| Key | Meaning |
|---|---|
| `start_mask` | The input mask resized to 32 × 32 |
| `probabilities` | Ignition probabilities at t+1 … t+steps, shape (steps, 32, 32) |
| `masks` | Predicted fire masks at t+1 … t+steps (0/1), shape (steps, 32, 32) |
| `burning_cells` | Number of burning cells now, t+1, t+2, … (for the Decision Tree) |

### 📊 Results

Training: the training and validation losses both fall quickly and end at about 0.007, with no sign of overfitting (`outputs/loss_curve.png`).

Test on the 300 unseen fires (2400 examples). The probabilities are cut at 0.2, a threshold chosen on the validation fires. The baseline copies the last mask.

| Method | Whole-page IoU | Whole-page F1 | New cells: precision | New cells: recall | New cells: F1 |
|---|---|---|---|---|---|
| Copy last mask (baseline) | 0.815 | 0.898 | 0.000 | 0.000 | 0.000 |
| ConvLSTM | 0.723 | 0.839 | 0.278 | 0.564 | 0.372 |

"New cells" are the cells that were empty on the last mask, which is where the fire actually spreads. The copy baseline scores well on the whole page because most cells do not change, but it can never predict a new burning cell. The ConvLSTM finds 56% of the new burning cells, at the price of false alarms, which suits a safety system where a missed fire costs more than a false alarm.

**Effect of the weather** (`src/wind_test.py`, a 3 × 3 fire, prediction at t+3):

| Wind (29 km/h) | Center moves right / left | Center moves down / up |
|---|---|---|
| to the right | +1.46 | +0.36 |
| to the down | −0.27 | +1.24 |
| to the left | −1.35 | +0.10 |
| to the up | −0.36 | −1.46 |

| Humidity | Burning cells at now, t+1, t+2, t+3 |
|---|---|
| 20% | 9, 16, 24, 34 |
| 50% | 9, 10, 12, 14 |
| 90% | 9, 9, 9, 9 |

The fire moves in the direction of the wind, and higher humidity slows the spread, as in the simulation.

### ⚠️ Limitations

- The training sequences are **simulated**, so the model learns the behaviour of the simulation, not real fire dynamics.
- The spread in the simulation is random. The model predicts ignition **probabilities**, and the remaining error comes from that randomness.
- The Algerian dataset is small (about 244 days), so the number of distinct real weather combinations is limited.
- The wind direction is not available in the dataset and is drawn randomly.
- The model is trained on 3 past masks, but the CNN gives only one. At prediction time, the single mask is repeated 3 times.
- Each predicted step is fed back as input, so errors add up: t+3 is less reliable than t+1.
- One time step and one grid cell have no fixed real-world duration or size.
- The CNN mask comes from Grad-CAM, so it is a rough shape and not a precise fire perimeter.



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
- **TOUDJI Yousra** — LSTM spread modelling
- **BOUNOUA Serine** — Decision Tree alerts