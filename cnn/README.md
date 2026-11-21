# Module 1 — CNN Fire Detection on Satellite Imagery

*Owner: OUALI Ahmed Yacine — FireWatch-AI project (ING4)*

This document explains everything done for the CNN module: the data, the models, the training, the tests and the results.

---

## 1. Role of the module in the project

The CNN is the **first step** of the FireWatch-AI pipeline:

```
Satellite image ──► [CNN] ──► P(fire) + fire mask ──► [LSTM] ──► predicted spread ──► [Decision Tree] ──► Alert level
```

For each satellite image, the module answers two questions:

1. **Is there a fire?** → a probability `P(fire)` between 0 and 1 and a label (`wildfire` / `nowildfire`).
2. **Where is it?** → a heatmap (Grad-CAM) and a binary **fire mask** of 32 × 32 cells, which is the starting state of the LSTM spread model.

`P(fire)` is also one of the inputs of the Decision Tree that chooses the alert level.

---

## 2. Dataset

**Wildfire Prediction Dataset (Satellite Images)** — Kaggle, author *abdelghaniaaba*  
<https://www.kaggle.com/datasets/abdelghaniaaba/wildfire-prediction-dataset>

- RGB satellite images, 350 × 350 px, from Québec, Canada
- 2 classes: `wildfire` (an area where a wildfire occurred) and `nowildfire`
- Already split into 3 folders

### 2.1 Download

The dataset is downloaded with `kagglehub`, which does not need a Kaggle API key:

```bash
python -m src.download_dataset
```

The script downloads the archive and copies `train/`, `valid/` and `test/` into `cnn/data/`. This folder is ignored by Git (about 1.5 GB).

### 2.2 Cleaning

Some files of the dataset are truncated and crash the image reader during training. `src/clean_dataset.py` opens and fully decodes every image, and deletes the ones that fail.

**Result: 2 corrupted images out of 42,850** were found and removed:

- `test/wildfire/-73.15884,46.38819.jpg`
- `train/nowildfire/-114.152378,51.027198.jpg`

### 2.3 Final split

| Split | wildfire | nowildfire | Total | Role |
|---|---|---|---|---|
| train | 15,750 | 14,499 | **30,249** | the model learns from these images |
| valid | 3,480 | 2,820 | **6,300** | checked after each epoch, selects the best model |
| test | 3,479 | 2,820 | **6,299** | final score, never seen during training |

The classes are roughly balanced (52 % / 48 % in train), so no class weighting was needed.

### 2.4 Pre-processing and augmentation

| Step | Train | Valid / Test |
|---|---|---|
| Resize | 128 × 128 | 128 × 128 |
| Horizontal + vertical flip | ✅ random | – |
| Rotation (up to 90°) | ✅ random | – |
| Colour jitter (brightness, contrast, saturation ±20 %) | ✅ random | – |
| Normalisation (ImageNet mean / std) | ✅ | ✅ |

Satellite images have no fixed "up" direction, so flips and rotations create realistic new examples. Colour jitter makes the model robust to lighting and sensor differences.

---

## 3. Models

Two approaches were compared. Both output **one logit**, and `P(fire) = sigmoid(logit)`.

### 3.1 Baseline CNN (built from scratch)

```
Input (3 × 128 × 128)
 → [Conv 3×3, 32]  → BatchNorm → ReLU → MaxPool   (64 × 64)
 → [Conv 3×3, 64]  → BatchNorm → ReLU → MaxPool   (32 × 32)
 → [Conv 3×3, 128] → BatchNorm → ReLU → MaxPool   (16 × 16)
 → [Conv 3×3, 256] → BatchNorm → ReLU → MaxPool   (8 × 8)
 → Global Average Pooling → Dropout(0.5) → Linear(256 → 1)
```

**0.39 M parameters.** It is the reference: what a simple CNN can learn on its own.

### 3.2 EfficientNet-B0 (transfer learning)

- Pre-trained on ImageNet (1.2 M natural images), loaded with the `timm` library.
- The original 1000-class head is replaced by a single output.
- The whole network is fine-tuned on the wildfire images.

**4.01 M parameters.** The pre-trained filters already recognise textures and shapes, so the model learns faster and better than the baseline.

---

## 4. Training

### 4.1 Settings

| Setting | Baseline CNN | EfficientNet-B0 |
|---|---|---|
| Input size | 128 × 128 | 128 × 128 |
| Loss | Binary Cross-Entropy (with logits) | Binary Cross-Entropy (with logits) |
| Optimizer | AdamW, lr = 1e-3, weight decay 1e-4 | AdamW, lr = 3e-4, weight decay 1e-4 |
| Scheduler | Cosine annealing | Cosine annealing |
| Epochs | 8 | 4 |
| Batch size | 32 | 32 |
| Model selection | best validation F1 | best validation F1 |
| Early stopping | patience 4 (not triggered) | patience 4 (not triggered) |
| Random seed | 42 | 42 |

### 4.2 Hardware and why 128 px

Training ran on a laptop **CPU** (AMD Ryzen 7 PRO 4750U, 8 cores, no NVIDIA GPU). Speed per epoch (224 px: estimated with a benchmark before training; 128 px: measured during the real training):

| Model | 224 px (estimated) | 128 px (measured) |
|---|---|---|
| Baseline CNN | ~28 min / epoch | ~11 min / epoch |
| EfficientNet-B0 | ~60 min / epoch | ~30 min / epoch |

At 224 px, training EfficientNet-B0 properly would have taken about 10 hours, so the input size was reduced to **128 px**. Real training time: about **1h30** for the baseline and **2 to 3 hours** for EfficientNet-B0.

### 4.3 Training history (validation set)

**Baseline CNN**

| Epoch | Train loss | Train F1 | Valid loss | Valid accuracy | Valid precision | Valid recall | Valid F1 |
|---|---|---|---|---|---|---|---|
| 1 | 0.2305 | 0.9148 | 0.4323 | 0.8089 | 0.9699 | 0.6750 | 0.7960 |
| 2 | 0.1903 | 0.9307 | 0.1420 | 0.9524 | 0.9441 | 0.9713 | 0.9575 |
| 3 | 0.1743 | 0.9367 | 0.2359 | 0.9048 | 0.9915 | 0.8348 | 0.9064 |
| 4 | 0.1616 | 0.9414 | 0.2014 | 0.9197 | 0.9837 | 0.8690 | 0.9228 |
| 5 | 0.1477 | 0.9472 | 0.1309 | 0.9495 | 0.9294 | 0.9833 | 0.9556 |
| 6 | 0.1359 | 0.9526 | 0.1115 | 0.9606 | 0.9496 | 0.9807 | 0.9649 |
| 7 | 0.1233 | 0.9576 | 0.1026 | 0.9641 | 0.9808 | 0.9537 | 0.9671 |
| **8** | 0.1154 | 0.9585 | **0.0901** | **0.9678** | 0.9740 | 0.9675 | **0.9707** ✅ |

The validation score goes up and down during the first epochs (normal with a high learning rate), then stabilises as the cosine scheduler lowers the learning rate. The best model is the last epoch.

![Baseline training curves](results/training_curves_baseline.png)

**EfficientNet-B0**

| Epoch | Train loss | Train F1 | Valid loss | Valid accuracy | Valid precision | Valid recall | Valid F1 |
|---|---|---|---|---|---|---|---|
| 1 | 0.2890 | 0.9395 | 0.1169 | 0.9563 | 0.9917 | 0.9287 | 0.9592 |
| 2 | 0.1090 | 0.9660 | 0.0599 | 0.9797 | 0.9864 | 0.9767 | 0.9815 |
| 3 | 0.0687 | 0.9773 | 0.0521 | 0.9810 | 0.9915 | 0.9739 | 0.9826 |
| **4** | 0.0529 | 0.9817 | **0.0499** | **0.9832** | 0.9918 | 0.9776 | **0.9847** ✅ |

After a single epoch, EfficientNet-B0 is already close to the best baseline result, thanks to pre-training. The validation loss decreases at every epoch and stays close to the training loss: **no sign of overfitting**.

![EfficientNet-B0 training curves](results/training_curves_efficientnet_b0.png)

The full log of both trainings is in [`results/training_log.txt`](results/training_log.txt).

---

## 5. Results on the test set

Test set: **6,299 images never seen during training** (3,479 `wildfire`, 2,820 `nowildfire`). Decision threshold: `P(fire) ≥ 0.5`.

### 5.1 Metrics

| Model | Accuracy | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|
| Baseline CNN | 97.59 % | 98.37 % | 97.24 % | 0.978 | 0.9973 |
| **EfficientNet-B0** | **98.70 %** | **99.42 %** | **98.22 %** | **0.988** | **0.9993** |

- **Accuracy**: share of images classified correctly.
- **Precision**: when the model says "fire", how often it is right.
- **Recall**: share of real fires that the model detects. **This is the most important metric**: a missed fire is much more dangerous than a false alarm.
- **AUC**: quality of the ranking of probabilities, whatever the threshold (1.0 = perfect).

### 5.2 Confusion matrices

| | Baseline CNN | EfficientNet-B0 |
|---|---|---|
| Fires detected (true positives) | 3,383 | **3,417** |
| **Fires missed (false negatives)** | 96 | **62** |
| False alarms (false positives) | 56 | **20** |
| No-fire correct (true negatives) | 2,764 | **2,800** |

EfficientNet-B0 misses **35 % fewer fires** (62 vs 96) and raises **64 % fewer false alarms** (20 vs 56).

| Baseline CNN | EfficientNet-B0 |
|---|---|
| ![](results/confusion_matrix_baseline.png) | ![](results/confusion_matrix_efficientnet_b0.png) |
| ![](results/roc_curve_baseline.png) | ![](results/roc_curve_efficientnet_b0.png) |

### 5.3 Model chosen

**EfficientNet-B0** is better on every metric, so it is the default model of the module (`models/best_efficientnet_b0.pt`) and the one used by the rest of the pipeline.

---

## 6. Fire localisation with Grad-CAM

### 6.1 Why Grad-CAM

The dataset only gives one label per image (fire / no fire), with **no pixel masks**, so a real segmentation network cannot be trained. Grad-CAM gives a localisation anyway (weakly-supervised segmentation):

1. Take the last convolutional layer of the network (`conv_head` for EfficientNet-B0).
2. Compute the gradient of the "fire" output with respect to this layer.
3. Weight each feature map by its average gradient and sum them → a heatmap of the regions that drove the "fire" decision.
4. Normalise the heatmap to [0, 1] and threshold it at **0.5** → binary fire mask.
5. Resize the mask to **32 × 32** for the LSTM grid.

If the model predicts `nowildfire`, the mask is **empty**, so the LSTM never starts a fire that does not exist.

### 6.2 Examples

Left: image and `P(fire)`. Middle: Grad-CAM heatmap (red = strong contribution to "fire"). Right: fire mask (white = burning).

![Grad-CAM examples](results/gradcam_examples.png)

On fire images, the heatmap covers the burned areas. On no-fire images (urban areas), `P(fire)` is 0.00, there is no heatmap and the mask is empty.

---

## 7. Interface with the other modules

The public function of the module is `detect_fire()` in `src/predict.py`:

```python
from src.predict import detect_fire

result = detect_fire("tile.jpg", grid_size=32)

result["fire_probability"]  # float in [0, 1]          → Decision Tree input
result["label"]             # "wildfire" | "nowildfire"
result["fire_mask"]         # np.ndarray (32, 32) uint8, 1 = burning cell → LSTM initial state
result["heatmap"]           # np.ndarray (32, 32) float in [0, 1]
```

- The model is loaded once and kept in memory, so repeated calls are fast.
- By default it uses `models/best_efficientnet_b0.pt`.

From the command line:

```bash
python -m src.predict --image path/to/tile.jpg --gradcam --grid-size 32
```

This prints the result as JSON and saves the mask (`.npy`) and the heatmap overlay (`.png`) in `results/`.

---

## 8. Tests and checks

| Check | Result |
|---|---|
| All 10 Python files compile | ✅ |
| Full pipeline on a small fake dataset (train → evaluate → Grad-CAM → predict) before using the real data | ✅ |
| Same pipeline after moving the code into `cnn/` (paths, loaders, both models, save / reload, `detect_fire`) | ✅ |
| Training and evaluation of both models finished without error | ✅ (exit code 0) |
| `detect_fire()` on 40 random `wildfire` test images | **40 / 40** detected |
| `detect_fire()` on 40 random `nowildfire` test images | **39 / 40** correct |
| Mask shape for the LSTM | always **(32, 32)**, type `uint8` |
| Mask when no fire is predicted | always **empty** (0 burning cells) |
| Mask size when a fire is predicted | 136 to 819 burning cells out of 1,024 (mean 403) |
| Grad-CAM figure checked visually | heatmaps on burned areas, none on urban images |

---

## 9. Limitations

- **What "wildfire" means in this dataset.** The `wildfire` images show areas where wildfires occurred (mostly forest), and most `nowildfire` images show cities and industrial areas. Part of what the model learns is therefore "forest vs. city" and not active flames or smoke. A dataset with active fires and more forest images in the `nowildfire` class would be a harder and more realistic test.
- **Rough localisation.** The Grad-CAM mask is a coarse area (computed on a 4 × 4 feature map at 128 px, then upscaled), not a precise fire perimeter.
- **Reduced resolution.** Images were resized from 350 to 128 px to train on CPU. A GPU and 224 px inputs would likely improve the results, especially the localisation.
- **Fixed threshold.** The threshold 0.5 was not tuned. Lowering it would increase recall (fewer missed fires) at the cost of more false alarms.

---

## 10. Reproduce the results

From the project root, with the virtual environment created from `requirements.txt`:

```bash
venv\Scripts\activate
cd cnn
python -m src.download_dataset
python -m src.clean_dataset
python -m src.train --model baseline --epochs 8 --lr 1e-3 --img-size 128
python -m src.evaluate --weights models/best_baseline.pt
python -m src.train --model efficientnet_b0 --epochs 4 --lr 3e-4 --img-size 128
python -m src.evaluate --weights models/best_efficientnet_b0.pt
python -m src.gradcam --weights models/best_efficientnet_b0.pt --n 8
```

On Windows, add `--num-workers 0` if the data loaders fail to start.

### Files of the module

```
cnn/
├── src/
│   ├── config.py            paths and hyper-parameters
│   ├── download_dataset.py  dataset download (kagglehub)
│   ├── clean_dataset.py     removes corrupted images
│   ├── dataset.py           data loaders and augmentations
│   ├── model.py             baseline CNN, EfficientNet-B0, save / load
│   ├── train.py             training loop, early stopping, curves
│   ├── evaluate.py          test metrics, confusion matrix, ROC curve
│   ├── gradcam.py           Grad-CAM heatmaps and fire masks
│   └── predict.py           detect_fire(): API for the other modules
├── results/                 curves, metrics, figures, training log
├── models/                  trained weights (.pt, not on GitHub)
└── data/                    dataset (not on GitHub)
```

### Environment

Python 3.12.10 · PyTorch 2.15.0 (CPU) · torchvision 0.29.2 · timm 1.0.31 · grad-cam 1.5.7 · scikit-learn · OpenCV · Matplotlib
