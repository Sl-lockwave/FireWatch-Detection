
# Decision Tree Module — FireWatch-Detection

*Owner: BOUNOUA Serine*

## Overview

The Decision Tree module is responsible for determining the wildfire alert level based on the outputs of two machine learning modules:

- **CNN (Member 1):** Detects wildfire in satellite images and returns the fire probability.
- **VLM (Member 2):** Estimates wind speed and air humidity from ground-level images using LLaVA or precomputed predictions.
- **Decision Tree (Member 3):** Combines these inputs to classify the situation into four alert levels and recommend an appropriate action.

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
 Fire Probability                 Wind Speed / Humidity
       |                                  |
       |                                  |
       +---------------+------------------+
                       |
                       v
                [Decision Tree]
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
| `fire_probability` | Probability of wildfire detected by the CNN | 0–1 |
| `wind_speed_kmh` | Wind speed estimated by the VLM | km/h |
| `humidity_percent` | Air humidity estimated by the VLM | % |

VLM level conversion:

| VLM Level | Wind Speed | Humidity |
|---|---:|---:|
| Low | 10 km/h | 25% |
| Medium | 25 km/h | 50% |
| High | 45 km/h | 80% |

## Alert Levels and Recommended Actions

| Alert Level | Recommended Action |
|---|---|
| Faible | Normal monitoring, no immediate action. |
| Modéré | Increase monitoring and notify field teams. |
| Élevé | Send firefighting teams and prepare evacuation of nearby areas. |
| Critique | Trigger immediate evacuation and mobilize all available resources. |

## Decision Tree Rules

The training scenarios are generated using predefined expert-inspired rules.

Main thresholds:

- Fire detection threshold: `0.5`
- Confirmed fire probability: `0.7`
- Strong fire probability: `0.9`
- Dangerous wind speed: `20 km/h`
- Extreme wind speed: `40 km/h`
- Dangerous humidity: `30%` or lower

When no fire is detected, the alert is normally `faible`. It becomes `modéré` when dangerous wind and low humidity occur together.

When fire is detected, the alert score increases according to fire probability, wind speed and humidity.

A weak fire detection (probability below `0.7`) cannot produce an alert above `modéré`.

## Files

| File | Role |
|---|---|
| `alert_core.py` | Configuration, thresholds, alert rules, CNN/VLM loaders and weather conversion |
| `generate_data.py` | Generates 3,000 synthetic training scenarios |
| `train_tree.py` | Trains and evaluates the Decision Tree |
| `pipeline.py` | Connects CNN, VLM and Decision Tree |
| `demo.py` | Demonstrates four alert scenarios and generates a results figure |
| `test_system.py` | Runs 21 automated system tests |
| `pick_demo_photos.py` | Selects ground-level photos from the VLM prediction cache |
| `data/scenarios.csv` | Generated training scenarios |
| `outputs/alert_tree.joblib` | Trained Decision Tree model |
| `outputs/tree_rules.txt` | Human-readable tree rules |
| `outputs/decision_tree.png` | Decision Tree visualization |
| `outputs/confusion_matrix_tree.png` | Confusion matrix |
| `outputs/demo_scenarios.png` | Demonstration results |

## Installation and Execution

Run commands from the project root.

Use a Python environment containing the required dependencies for the Decision Tree, CNN and VLM modules.

### 1. Generate training data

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

The demonstration presents four scenarios:

1. No fire, calm weather.
2. Fire, low wind and high humidity.
3. Fire, medium wind and medium humidity.
4. Fire, strong wind and dry air.

It displays the fire probability, weather conditions, alert level and recommended action.

The generated figure is saved to:

```text
decision_tree/outputs/demo_scenarios.png
```

### 4. Run automated tests

```bash
python decision_tree/test_system.py
```

Expected result:

```text
21/21 tests passed
```

### 5. Run the integrated pipeline

```bash
python decision_tree/pipeline.py --image path/to/satellite_image.jpg --photo path/to/ground_photo.jpg
```

The pipeline:

1. Loads the CNN and detects wildfire in the satellite image.
2. Retrieves wind and humidity predictions from the VLM cache.
3. Uses the Decision Tree to determine the alert level.
4. Returns the recommended action.

The `--gpu` option allows the VLM to run its model instead of relying only on cached predictions:

```bash
python decision_tree/pipeline.py --image path/to/satellite_image.jpg --photo path/to/ground_photo.jpg --gpu
```

The VLM cache is located at:

```text
vlm/outputs/vlm_predictions.csv
```

## Model Training Results

The Decision Tree is trained using 3,000 synthetically generated scenarios.

Training configuration:

- Algorithm: `DecisionTreeClassifier`
- Maximum depth: 7
- Minimum samples per leaf: 15
- Class weights: Balanced
- Random state: 42
- Training samples: 2,400
- Test samples: 600

| Metric | Result |
|---|---:|
| Test accuracy | 99.7% |
| 5-fold cross-validation | 99.3% (± 0.2%) |
| Automated tests | 21/21 passed |

**Important:** These accuracy results measure how well the Decision Tree reproduces the rules used to generate the synthetic labels. They do not represent real-world wildfire prediction accuracy.

## Limitations

- Training labels are generated using predefined rules, not real emergency or evacuation decisions.
- The alert thresholds are manually defined and require validation by wildfire management experts.
- The VLM may use cached predictions when the original model is not executed.
- If a ground-level image is not found in the cache and model execution is disabled, fallback weather values are used.
- Real-world performance depends on the quality of the CNN and VLM predictions.
