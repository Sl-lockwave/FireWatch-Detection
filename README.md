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

```bash
pip install kaggle
# Put your kaggle.json in ~/.kaggle/ (Windows: C:\Users\<you>\.kaggle\)
kaggle datasets download -d abdelghaniaaba/wildfire-prediction-dataset -p data/ --unzip
```

Expected structure:

```
data/
├── train/{wildfire,nowildfire}/
├── valid/{wildfire,nowildfire}/
└── test/{wildfire,nowildfire}/
```

> ⚠️ A few images in the dataset are corrupted. Run `python -m src.clean_dataset` to remove them before training.

### 🧠 Model

Two approaches are compared in the report:

1. **Baseline CNN** built from scratch: 4 × (Conv → BatchNorm → ReLU → MaxPool) + Dropout + FC.
2. **Transfer learning**: **EfficientNet-B0** or **ResNet-50** pre-trained on ImageNet, fine-tuned for 2 classes.

| Setting | Value |
|---|---|
| Input size | 224 × 224 |
| Augmentation | flips, rotation, colour jitter |
| Loss | Binary Cross-Entropy |
| Optimizer | AdamW, lr = 1e-4 |
| Scheduler | Cosine annealing |
| Epochs | 10–20 with early stopping |
| Batch size | 32 |

### 📊 Results

*To be completed after training.*

| Model | Accuracy | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|
| Baseline CNN | – | – | – | – | – |
| EfficientNet-B0 | – | – | – | – | – |

> In fire detection, **recall** is the priority metric: a missed fire (false negative) costs far more than a false alarm.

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
- At each time step, every burning cell can ignite its 4 neighbours with a probability.
- **Wind** increases that probability in the wind direction and decreases it against the wind.
- **Humidity** decreases the probability everywhere.
- Each simulated fire starts from 1 to 3 burning cells and runs for a fixed number of steps.
- **Wind speed and humidity** come from randomly chosen real days of the Algerian dataset. The **wind direction** is not in the dataset, so it is drawn randomly.

| Setting | Value |
|---|---|
| Grid size | 32 × 32 |
| Steps per fire | 10 (11 pictures per fire) |
| Base spread chance | 0.25 |
| Number of simulated fires | 2000 |

Generated data (`fire_data.npz`, not tracked by Git):

| Array | Shape | Meaning |
|---|---|---|
| `pictures` | (fires, steps + 1, 32, 32) | The fire mask at each time step |
| `conditions` | (fires, 3) | Wind x, wind y, humidity |

#### Generate the data

```bash
cd lstm
pip install numpy pandas matplotlib
python src/data_pipeline.py
```

This creates `data/fire_data.npz` and a preview image `outputs/example_fire.png`.

### 🧠 Model

A **ConvLSTM** built with PyTorch. It reads the first masks of a fire together with the wind and humidity values, and predicts the next mask.

| Setting | Value |
|---|---|
| Input | the previous masks of a fire + wind x, wind y, humidity |
| Output | the next fire mask(s) |
| Loss | *to be completed* |
| Optimizer | *to be completed* |
| Epochs | *to be completed* |
| Batch size | *to be completed* |

#### Interface with the other modules

- **From the CNN:** a binary fire mask, resized to the grid size (32 × 32) before it enters the LSTM.
- **Wind and humidity:** values from the dataset, or entered by the user in the demo.
- **To the Decision Tree:** the predicted masks at t+1, t+2, t+3, … (for example, the burning area and its growth rate).

### 📊 Results

*To be completed after training.*

| Model | Pixel accuracy | IoU | F1 | MSE |
|---|---|---|---|---|
| ConvLSTM | – | – | – | – |

### ⚠️ Limitations

- The training sequences are **simulated**, so the model learns the behaviour of the simulation, not real fire dynamics.
- The Algerian dataset is small (about 244 days), so the number of distinct real weather combinations is limited.
- The wind direction is not available in the dataset and is drawn randomly.
- The CNN mask comes from Grad-CAM, so it is a rough shape and not a precise fire perimeter.

---

## Module 3/3 — Alert Decision with a Decision Tree

*Owner: BOUNOUA Serine — to be completed.*

---

## 🛠️ Tech stack

Python 3.10+ · PyTorch · torchvision · timm · OpenCV · scikit-learn · Matplotlib · Grad-CAM

---

## 👥 Team

- **OUALI Ahmed Yacine** — CNN detection
- **TOUDJI Yousra** — LSTM spread modelling
- **BOUNOUA Serine** — Decision Tree alerts