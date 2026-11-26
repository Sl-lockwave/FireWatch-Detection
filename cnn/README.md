# Module 1 — CNN Fire Detection on Satellite Imagery

*Owner: OUALI Ahmed Yacine — FireWatch-AI project (ING4)*

This document explains everything done for the CNN module: the data and its cleaning, the models, the training, the tests and the results.

---

## 1. Role of the module

- **Input:** a Sentinel-2 satellite image.
- **Output:** **fire** or **no fire** (`wildfire` / `nowildfire`), with the probability `P(fire)` between 0 and 1.

```
Satellite image ──► [CNN] ──► fire / no fire ──► [LSTM] ──► predicted spread ──► [Decision Tree] ──► Alert level
```

---

## 2. Dataset

**California Sentinel-2 Active-Fire Dataset** (v1.0, CC BY 4.0) — Zenodo: <https://zenodo.org/records/22713948> · paper: <https://arxiv.org/abs/2609.16199>

- 2,148 Sentinel-2 image chips of **25 California wildfires** (2020–2026)
- **512 × 512 px at 20 m per pixel** (about 10 km × 10 km per image)
- **False colour: R = B12 (SWIR2), G = B11 (SWIR1), B = B8A (NIR)**. Active fire emits strongly in the short-wave infrared, so flames appear bright orange / red
- One mask per image marking the burning pixels (`0` background, `1` active fire, `255` no data), and **233 test images re-labelled by hand** by an analyst

### 2.1 Download and preparation

From the `cnn/` folder:

```bash
python -m src.download_dataset
```

The script downloads the archive (937 MB, md5 checked), converts the masks into fire / no-fire labels, cleans the labels (section 2.3) and builds:

```
cnn/data/
├── train/{wildfire,nowildfire}/
├── valid/{wildfire,nowildfire}/
└── test/{wildfire,nowildfire}/
```

**Label of an image:** `wildfire` if its mask contains active-fire pixels, `nowildfire` if it contains none. The no-fire images come from the same areas and dates as the fire images (forest, shrubland, burn scars, smoke, clouds), so the model has to find the fire itself, not a type of landscape.

### 2.2 Split by fire

The official split is kept. It puts **whole fires** in each set, so the test fires are **never seen during training**:

| Set | Fires |
|---|---|
| train | 18 fires |
| valid | 3 fires (Castle, McCash, Bobcat) |
| test | 4 fires (Slater, Hopkins, Caldwell, Windy) |

### 2.3 Cleaning

**Integrity checks:**

| Check | Result |
|---|---|
| Archive (md5) | correct |
| Corrupted images | 0 |
| Exact duplicate images (MD5 hash) | 0 |
| Masks consistent with the dataset's summary table | 2,148 / 2,148 |
| No-data areas | always < 50 % of the image (4 % on average) |

**Reliability of the automatic fire labels**, measured against the analyst's hand labels (233 test images):

| Size of the fire in the automatic mask | Confirmed by the analyst |
|---|---|
| fewer than 10 pixels | **38 %** (9 / 24) |
| 10 to 99 pixels | 60 % (9 / 15) |
| 100 pixels or more | **95 %** (36 / 38) |

Very small automatic "fires" are mostly bright clouds, smoke or reflections. **Cleaning rules:**

1. Images with **1 to 9 fire pixels are removed** from train and valid (151 images): they cannot be trusted as fire nor as no fire.
2. On the test set, the **analyst label replaces the automatic label** for the 233 hand-checked images (**24 labels corrected**).
3. Uncertain test images (1 to 9 fire pixels) not checked by the analyst are removed (20 images).

Every image and every decision is logged in [`results/dataset_cleaning.csv`](results/dataset_cleaning.csv).

**Final dataset (1,977 images):**

| Set | wildfire | nowildfire | Total |
|---|---|---|---|
| train | 419 | 922 | **1,341** |
| valid | 115 | 109 | **224** |
| test | 114 | 298 | **412** |

The 233 analyst-checked test images (55 fire, 178 no fire) are also evaluated separately as a **hand-verified subset**.

### 2.4 Pre-processing and augmentation

| Step | Train | Valid / Test |
|---|---|---|
| Resize 512 → 384 × 384 | ✅ | ✅ |
| Horizontal + vertical flip | ✅ random | – |
| Rotation (up to 90°) | ✅ random | – |
| Colour jitter (brightness, contrast, saturation ±20 %) | ✅ random | – |
| Normalisation (ImageNet mean / std) | ✅ | ✅ |

The fires are small (median 79 burning pixels out of 262,144), so the images are kept at a high resolution (384 px).

---

## 3. Models

Two approaches are compared. Both output **one logit**, and `P(fire) = sigmoid(logit)`.

### 3.1 Baseline CNN (built from scratch)

```
Input (3 × 384 × 384)
 → [Conv 3×3, 32]  → BatchNorm → ReLU → MaxPool   (192 × 192)
 → [Conv 3×3, 64]  → BatchNorm → ReLU → MaxPool   (96 × 96)
 → [Conv 3×3, 128] → BatchNorm → ReLU → MaxPool   (48 × 48)
 → [Conv 3×3, 256] → BatchNorm → ReLU → MaxPool   (24 × 24)
 → Global Average Pooling → Dropout(0.5) → Linear(256 → 1)
```

**0.39 M parameters.** The reference: what a simple CNN can learn on its own.

### 3.2 EfficientNet-B0 (transfer learning)

- Pre-trained on ImageNet, loaded with the `timm` library.
- The 1000-class head is replaced by a single output, and the whole network is fine-tuned.

**4.01 M parameters.**

---

## 4. Training

### 4.1 Settings

| Setting | Baseline CNN | EfficientNet-B0 |
|---|---|---|
| Input size | 384 × 384 | 384 × 384 |
| Loss | Binary Cross-Entropy (with logits), fire class weighted × 2.2 | same |
| Optimizer | AdamW, lr = 1e-3, weight decay 1e-4 | AdamW, lr = 3e-4, weight decay 1e-4 |
| Scheduler | Cosine annealing | Cosine annealing |
| Epochs | 8 max, early stopping (patience 4) → stopped after 6 | 8 |
| Batch size | 16 | 16 |
| Model selection | best validation F1 | best validation F1 |
| Random seed | 42 | 42 |

**Class weighting:** the training set has 2.2 times more no-fire images (922) than fire images (419). The fire class is weighted by `n_nofire / n_fire = 2.2` in the loss, so that the model does not neglect fires.

**Hardware:** laptop CPU (AMD Ryzen 7 PRO 4750U, no GPU). About 15 to 18 min per epoch for EfficientNet-B0 and 11 to 13 min for the baseline.

### 4.2 Training history (validation set)

**EfficientNet-B0**

| Epoch | Train loss | Train F1 | Valid loss | Valid F1 | Valid recall |
|---|---|---|---|---|---|
| 1 | 1.8468 | 0.6254 | 2.2452 | 0.7006 | 0.9565 |
| 2 | 0.8110 | 0.7566 | 0.3841 | 0.9474 | 0.9391 |
| 3 | 0.5403 | 0.8205 | 0.5381 | 0.8880 | 0.9304 |
| 4 | 0.5892 | 0.8081 | 0.4546 | 0.8340 | 0.9391 |
| 5 | 0.3741 | 0.8581 | 0.4247 | 0.8807 | 0.9304 |
| **6** | 0.2801 | 0.8894 | **0.2971** | **0.9511** ✅ | 0.9304 |
| 7 | 0.2598 | 0.8975 | 0.2856 | 0.9185 | 0.9304 |
| 8 | 0.2328 | 0.9023 | 0.2892 | 0.9351 | 0.9391 |

![EfficientNet-B0 training curves](results/training_curves_efficientnet_b0.png)

**Baseline CNN**

| Epoch | Train loss | Train F1 | Valid loss | Valid F1 | Valid recall |
|---|---|---|---|---|---|
| 1 | 0.8897 | 0.5300 | 1.0246 | 0.6631 | 0.5391 |
| **2** | 0.8151 | 0.5894 | **0.7210** | **0.7769** ✅ | 0.8783 |
| 3 | 0.7501 | 0.6378 | 0.8593 | 0.7219 | 0.9478 |
| 4 | 0.6954 | 0.6644 | 0.8525 | 0.7128 | 0.5826 |
| 5 | 0.6891 | 0.6674 | 0.7323 | 0.7357 | 0.8957 |
| 6 | 0.6563 | 0.6720 | 0.7674 | 0.7708 | 0.6435 |

Early stopping after epoch 6 (no improvement for 4 epochs).

![Baseline training curves](results/training_curves_baseline.png)

The validation scores vary from one epoch to the next because the validation set is small (224 images, 3 fires). The full log is in [`results/training_log.txt`](results/training_log.txt).

---

## 5. Results

### 5.1 Test set (412 images, 4 fires never seen during training)

| Model | Accuracy | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|
| Baseline CNN | 76.70 % | 55.42 % | 80.70 % | 0.657 | 0.8767 |
| **EfficientNet-B0** | **93.20 %** | **85.25 %** | **91.23 %** | **0.881** | **0.9821** |

### 5.2 Hand-verified subset (233 test images labelled by an analyst)

| Model | Accuracy | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|
| Baseline CNN | 78.54 % | 52.81 % | 85.45 % | 0.653 | 0.8962 |
| **EfficientNet-B0** | **93.13 %** | **80.00 %** | **94.55 %** | **0.867** | **0.9855** |

- **Recall** (share of real fires detected) is the most important metric: a missed fire is much more dangerous than a false alarm.
- **Precision** is lower than recall: the model raises some false alarms. Looking at the 18 false alarms of EfficientNet-B0 on the test set: most are **recent burn scars** (dark burned ground just after a fire), a few contain **bright clouds or haze**, and many are borderline (P(fire) between 0.50 and 0.65).

### 5.3 Confusion matrices (test set)

| | Baseline CNN | EfficientNet-B0 |
|---|---|---|
| Fires detected (true positives) | 92 | **104** |
| **Fires missed (false negatives)** | 22 | **10** |
| False alarms (false positives) | 74 | **18** |
| No-fire correct (true negatives) | 224 | **280** |

| Baseline CNN | EfficientNet-B0 |
|---|---|
| ![](results/confusion_matrix_baseline.png) | ![](results/confusion_matrix_efficientnet_b0.png) |
| ![](results/roc_curve_baseline.png) | ![](results/roc_curve_efficientnet_b0.png) |

### 5.4 Model chosen

**EfficientNet-B0** is better on every metric: it misses fewer than half as many fires (10 vs 22) and raises four times fewer false alarms (18 vs 74). Pre-training on ImageNet makes the difference on a small dataset (1,341 training images). It is the default model of the module (`models/best_efficientnet_b0.pt`).

---

## 6. Does the model look at the fire? (Grad-CAM)

Grad-CAM shows which regions of the image drove the "fire" decision (red = strong contribution). It is not an output of the module: it is used to check that the model looks at sensible areas.

1. Take the last convolutional layer of the network (`conv_head` for EfficientNet-B0).
2. Compute the gradient of the "fire" output with respect to this layer.
3. Weight each feature map by its average gradient and sum them → heatmap.

![Grad-CAM examples](results/gradcam_examples.png)

On fire images, the red areas are **on the active fire** (the small orange / red spots). On no-fire images, `P(fire)` stays close to 0; Grad-CAM still highlights the "most suspicious" region of the image, because the heatmap is normalised per image.

**Test on an image from outside the dataset:** on a real satellite image of an active wildfire found online (false colour, different date and place), the crop centred on the fire gets **P(fire) = 100 %**, and crops of forest, mountains or smoke without fire get **less than 5 %**. Grad-CAM points to the flames.

---

## 7. Using the model

```python
from src.predict import detect_fire

result = detect_fire("chip.png")

result["label"]             # "wildfire" | "nowildfire"
result["fire_probability"]  # float in [0, 1], 4 decimals (e.g. 0.9807 = 98.07 %)
```

From the command line:

```bash
python -m src.predict --image path/to/chip.png
```

```json
{
  "label": "wildfire",
  "fire_probability": 1.0
}
```

The model expects **Sentinel-2 images in the same false colour** (B12, B11, B8A). Normal-colour photos are outside what it was trained on.

---

## 8. Tests and checks

| Check | Result |
|---|---|
| All Python files compile | ✅ |
| Dataset cleaning: corrupted, duplicates, masks vs summary table | 0 / 0 / 2,148 consistent |
| Training and evaluation of both models | finished without error (exit code 0) |
| Test metrics recomputed and compared with the saved JSON files | identical |
| Grad-CAM on fire images | red areas on the active fires |
| `detect_fire()` on the 3 example images of the interface | large fire 100 %, small fire (145 px) 100 %, no fire 0.00 % |
| Image from outside the dataset (real active wildfire) | fire crop 100 %, forest / mountains / smoke < 5 % |

---

## 9. Limitations

- **One region, one satellite.** All images are Sentinel-2 false colour over California. Other sensors, colours or regions are outside the training data.
- **Automatic training labels.** Even after cleaning, the training labels come from an infrared rule, not from a human. The rule is confirmed for 95 % of large fires but only 60 % of medium ones (10 to 99 pixels).
- **Small dataset.** 1,341 training images from 18 fires; the test set covers 4 fires. The scores would vary with other fires.
- **False alarms on burn scars and clouds.** Recently burned ground and bright clouds can look like active fire in the infrared; they cause most false alarms. The images are not cloud-masked.
- **Fixed threshold.** The threshold 0.5 was not tuned. Lowering it would increase recall at the cost of more false alarms.

---

## 10. Reproduce the results

From the project root, with the virtual environment created from `requirements.txt`:

```bash
venv\Scripts\activate
cd cnn
python -m src.download_dataset
python -m src.train --model efficientnet_b0 --epochs 8
python -m src.evaluate --weights models/best_efficientnet_b0.pt
python -m src.evaluate --weights models/best_efficientnet_b0.pt --analyst-only
python -m src.train --model baseline --epochs 8 --lr 1e-3
python -m src.evaluate --weights models/best_baseline.pt
python -m src.gradcam --n 8
```

On Windows, add `--num-workers 0` if the data loaders fail to start.

### Files of the module

```
cnn/
├── src/
│   ├── config.py            paths and hyper-parameters
│   ├── download_dataset.py  download, label conversion and cleaning
│   ├── clean_dataset.py     checks for corrupted images
│   ├── dataset.py           data loaders and augmentations
│   ├── model.py             baseline CNN, EfficientNet-B0, save / load
│   ├── train.py             training loop, class weighting, early stopping, curves
│   ├── evaluate.py          test metrics, confusion matrix, ROC curve
│   ├── gradcam.py           Grad-CAM heatmaps (explanation figure)
│   └── predict.py           detect_fire(): fire / no fire for one image
├── results/                 curves, metrics, figures, training log, cleaning log
├── models/                  trained weights (best_efficientnet_b0.pt is on GitHub)
└── data/                    dataset (not on GitHub)
```

### Environment

Python 3.12.10 · PyTorch 2.15.0 (CPU) · torchvision 0.29.2 · timm 1.0.31 · grad-cam 1.5.7 · scikit-learn · OpenCV · Matplotlib
