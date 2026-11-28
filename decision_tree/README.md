
# Decision Tree Module — FireWatch-Detection

*Owner: BOUNOUA Serine*

## Overview

The Decision Tree module determines the wildfire alert level from the **results** of two other modules:

- **CNN (Member 1):** detects wildfire in a satellite image and returns the fire probability.
- **VLM (Member 2):** estimates wind speed and air humidity from a ground-level photo (LLaVA-1.5-7B, or precomputed predictions) as three levels, `Low`, `Medium` and `High`.
- **Decision Tree (Member 3):** combines these results, classifies the situation into four alert levels and recommends an action.

The Decision Tree **does not receive images**: it only takes the numerical outputs of the CNN and of the VLM.

The four alert levels are:

- `faible` — Low
- `modéré` — Moderate
- `élevé` — High
- `critique` — Critical

## Architecture

```text
 Satellite Image                  Ground-Level Photo
       |                                  |
       v                                  v
   [CNN Model]                        [VLM Model]
 EfficientNet-B0                   LLaVA-1.5-7B
       |                                  |
       v                                  v
 fire_probability               wind_speed_kmh / humidity_percent
       |                                  |
       +---------------+------------------+
                       |
                       v
                [Decision Tree]       <- only these 3 numbers
                       |
                       v
                 Alert Level
                       |
                       v
               Recommended Action
```

## Features

The Decision Tree uses three numerical input features:

| Feature | Description | Unit |
|---|---|---|
| `fire_probability` | Probability of wildfire given by the CNN | 0–1 |
| `wind_speed_kmh` | Wind speed estimated by the VLM | km/h |
| `humidity_percent` | Air humidity estimated by the VLM | % |

VLM level conversion (conventions chosen by the team, not measurements):

| VLM level | Wind speed | Humidity |
|---|---:|---:|
| Low | 10 km/h | 25 % |
| Medium | 25 km/h | 50 % |
| High | 45 km/h | 80 % |

## Alert Levels and Recommended Actions

| Alert level | Recommended action |
|---|---|
| Faible | Normal monitoring, no immediate action. |
| Modéré | Increase monitoring and notify field teams. |
| Élevé | Send firefighting teams and prepare evacuation of nearby areas. |
| Critique | Trigger immediate evacuation and mobilize all available resources. |

## Alert Rules (used to generate the training labels)

| Case | Rule |
|---|---|
| No fire detected (P < 0.5) | `faible`, or `modéré` if wind ≥ 20 km/h **and** humidity ≤ 30 % |
| Fire detected (P ≥ 0.5) | score = confidence + wind + humidity (0 to 4 points) |

- Confidence: P ≥ 0.9 → 1 point.
- Wind: ≥ 20 km/h → 1 point, ≥ 40 km/h → 2 points.
- Humidity: ≤ 30 % → 1 point.
- Score 0–1 → `modéré`, 2 → `élevé`, 3 or more → `critique`.
- A weak detection (P < 0.7) never goes above `modéré`: the fire must be confirmed before an evacuation.

Main thresholds: fire detection `0.5`, confirmed fire `0.7`, strong fire `0.9`, dangerous wind `20 km/h`, extreme wind `40 km/h`, dry air `30 %`.

Result for a confirmed fire with the four combinations observed in the VLM output:

| Wind | Humidity | Alert |
|---|---|---|
| Low | High | `modéré` |
| Low | Low | `élevé` |
| Medium | Medium | `élevé` |
| High | Low | `critique` |

## Files

| File | Role |
|---|---|
| `alert_core.py` | Configuration, thresholds, alert rules, CNN/VLM loaders and level-to-number conversion |
| `generate_data.py` | Generates 3,000 synthetic training scenarios |
| `train_tree.py` | Trains and evaluates the Decision Tree |
| `pipeline.py` | Takes the CNN and VLM results and returns the alert level |
| `demo.py` | Demonstrates four alert scenarios and generates a results figure |
| `test_system.py` | Runs 23 automated tests |
| `data/scenarios.csv` | Generated training scenarios (not tracked by Git) |
| `outputs/alert_tree.joblib` | Trained Decision Tree |
| `outputs/tree_rules.txt` | Human-readable tree rules |
| `outputs/decision_tree.png` | Decision Tree visualization |
| `outputs/confusion_matrix_tree.png` | Confusion matrix |
| `outputs/demo_scenarios.png` | Demonstration results |

## Installation and Execution

Run all commands from the project root, in an environment with `numpy`, `pandas`, `scikit-learn`, `matplotlib` and `joblib`.

### 1. Generate the training data

```bash
python decision_tree/generate_data.py
```

### 2. Train the Decision Tree

```bash
python decision_tree/train_tree.py
```

### 3. Run the demonstration

```bash
python decision_tree/demo.py
```

The demonstration presents four scenarios, each defined by a CNN result and a VLM result:

1. No fire, calm weather.
2. Fire, low wind and high humidity.
3. Fire, medium wind and medium humidity.
4. Fire, strong wind and dry air.

It prints the fire probability, the weather, the alert level and the recommended action, and saves a figure to `decision_tree/outputs/demo_scenarios.png`.

### 4. Run the automated tests

```bash
python decision_tree/test_system.py
```

Expected result:

```text
23/23 tests réussis
```

### 5. Use the Decision Tree on CNN and VLM results

From the command line:

```bash
python decision_tree/pipeline.py --p 0.98 --wind-level High --humidity-level Low
python decision_tree/pipeline.py --p 0.98 --wind 45 --humidity 25
```

From Python:

```python
from pipeline import run_from_results, decide_alert

# outputs of the other modules
cnn_result = {"label": "wildfire", "fire_probability": 0.98}   # CNN
vlm_result = {"wind_speed": "High", "humidity": "Low"}          # VLM (levels)
# or: {"wind_kmh": 45, "humidity_pct": 25}                      # VLM (numbers)

result = run_from_results(cnn_result, vlm_result)
result["niveau"]    # "critique"
result["action"]    # recommended action

# or directly with the three numbers
decide_alert(0.98, 45, 25)   # fire_probability, wind_speed_kmh, humidity_percent
```

## Model Training Results

The Decision Tree is trained on 3,000 synthetically generated scenarios.

Training configuration:

- Algorithm: `DecisionTreeClassifier`
- Maximum depth: 7
- Minimum samples per leaf: 15
- Class weights: balanced
- Random state: 42
- Training samples: 2,400
- Test samples: 600

| Metric | Result |
|---|---:|
| Test accuracy | 99.7 % |
| 5-fold cross-validation | 99.3 % (± 0.2 %) |
| Automated tests | 23 / 23 passed |

**Important:** these accuracy results measure how well the Decision Tree reproduces the rules used to generate the synthetic labels. They do not represent real-world wildfire prediction accuracy.

## Limitations

- Training labels are generated by predefined rules, not by real emergency or evacuation decisions.
- The alert thresholds are chosen by hand and must be validated by wildfire management experts.
- The tree uses only three inputs: temperature, wind direction and fire spread are not available.
- Wind speed and humidity are **visual pseudo-labels** from the VLM (no ground truth, only 4 of the 9 combinations observed, humidity mostly reflects the prompt), not physical measurements.
- The CNN image (satellite) and the VLM image (ground-level photo) are not of the same fire, so a scenario combines their results by convention.
- Real-world performance depends on the quality of the CNN and VLM predictions.