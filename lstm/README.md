# LSTM Module — Fire Spread Prediction

Part of **FireWatch-AI**. This module takes a fire mask and predicts how the fire will spread, according to wind and humidity.

*Owner: TOUDJI Yousra*

## What it does

```
CNN fire mask (32x32) + wind + humidity ──► [ConvLSTM] ──► predicted masks at t+1, t+2, t+3 ──► Decision Tree
```

- **Input:** a binary fire mask (resized to 32 × 32), wind x, wind y, humidity.
- **Output:** the predicted fire masks for the next time steps.

## Why a simulation?

The Algerian Forest Fires dataset has real weather (wind speed, humidity) but no fire maps over time. So we generate fire-spread sequences with a grid simulation driven by the real weather values. The wind direction is not in the dataset, so it is drawn randomly.

## Folder structure

```
lstm/
├── data/        input files and generated data
├── src/         code (simulation, training, prediction)
├── outputs/     plots and the trained model
└── README.md
```

## How to run

```bash
cd lstm
python -m venv venv
venv\Scripts\activate          # Windows
pip install numpy pandas matplotlib torch
```

The simulation, training and prediction scripts will be added to `src/` as the module progresses, with run instructions here.

## Status

- [ ] Fire-spread simulation
- [ ] Real weather from the Algerian dataset
- [ ] ConvLSTM training
- [ ] Evaluation and plots
- [ ] Prediction function for the other modules

See the main [README](../README.md) for the full project description and limitations.