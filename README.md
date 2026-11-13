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

*Owner: TOUDJI Yousra — to be completed.*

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
