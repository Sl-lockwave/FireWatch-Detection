# Decision Tree Module — Alert Levels and Integration

Part of **FireWatch-AI**. Combines the CNN (fire detection) and the LSTM (fire spread) and decides the alert level: **faible, modéré, élevé, critique**.

```
image ──► [CNN] ──► P(fire) + fire mask ──► [LSTM + wind/humidity] ──► spread at t+3 ──┐
                                                                                       ├─► [Decision Tree] ──► alert level
weather (wind, humidity, temperature) ─────────────────────────────────────────────────┘
```

## Files

| File | Role |
|---|---|
| `alert_core.py` | Features, alert rules and thresholds, loaders for the CNN and LSTM |
| `generate_data.py` | Builds `data/scenarios.csv` (CNN-like fire masks + weather + real LSTM spread + rule-based label) |
| `train_tree.py` | Trains and evaluates the tree, saves `outputs/alert_tree.joblib`, rules and plots |
| `pipeline.py` | Full chain: image + weather → CNN → LSTM → tree → alert |
| `demo.py` | Final demonstration: 4 scenarios, summary table and figure `outputs/demo_scenarios.png` |
| `extract_demo_images.py` | Builds the 2 demo images (fire / no fire) from `cnn/results/gradcam_examples.png` |
| `test_system.py` | 21 automated tests of the complete system with the real models |

## How to run (from the repo root)

```bash
pip install -r requirements.txt
python decision_tree/generate_data.py   # 1. build the training scenarios (uses the real LSTM)
python decision_tree/train_tree.py      # 2. train and evaluate the tree
python decision_tree/demo.py            # 3. final demonstration (4 scenarios + figure)
python decision_tree/test_system.py     # 4. automated tests of the whole system
python decision_tree/pipeline.py --image path/to/tile.jpg --wind 22 --wind-dir 90 --humidity 25 --temp 36
```

The pipeline needs the trained CNN weights `cnn/models/best_efficientnet_b0.pt`.

## Alert rules (used to label the training scenarios)

The datasets contain no alert levels, so labels come from documented expert rules (`rule_based_level` in `alert_core.py`).

- **No fire detected** (P < 0.5): `faible`, or `modéré` if at least 2 dangerous weather conditions.
- **Fire detected**: score = size at t+3 (0–2) + spread gain (0–2) + weather (0–3).
  - size at t+3: ≥ 60% of the grid → 2, ≥ 35% → 1
  - spread gain (extra burning area between now and t+3): ≥ 15% of the grid → 2, ≥ 5% → 1
  - weather: wind ≥ 20 km/h, humidity ≤ 30%, temperature ≥ 35 °C → 1 point each
  - score 0–1 → `modéré`, 2–3 → `élevé`, ≥ 4 → `critique`
  - weak detection (P < 0.7) is capped at `modéré`

  ## Model and results

`DecisionTreeClassifier` (max depth 9, min 15 samples per leaf, balanced class weights), trained on 2,400 generated scenarios and tested on 600 unseen ones.

| Metric | Value |
|---|---|
| Test accuracy | 94.0 % |
| 5-fold cross-validation | 94.7 % (± 0.8) |
| Automated system tests | 21 / 21 passed |

Outputs in `outputs/`: `alert_tree.joblib` (trained model), `tree_rules.txt` (rules as text), `decision_tree.png`, `confusion_matrix_tree.png`, `demo_scenarios.png`.

## Limitations

- Alert labels come from rules, not from real evacuation decisions: the tree's accuracy measures how well it reproduces these rules.
- The thresholds (wind, humidity, temperature, burning area) are chosen by hand and should be validated with fire-fighting experts.
- The LSTM was trained on simulated fires that start from 1 to 3 cells, while the CNN masks cover 136 to 819 cells, so the predicted spread on such large masks is an extrapolation.
- The inputs inherit the limitations of the other modules: coarse Grad-CAM mask, simulated spread, wind direction not available in the real dataset.