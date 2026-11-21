"""
Data pipeline: loads the Algerian Forest Fires dataset and generates the fire-spread data used to train the LSTM.

load_clean_data() returns a table with one row per real day (244 rows),
with numeric columns, ready to be used by the fire simulation.

"""

import pandas as pd
import numpy as np

FILE = "data/Algerian_forest_fires_dataset.csv"

# Columns we want as real numbers
NUMERIC_COLS = ["day", "month", "year", "Temperature", "RH", "Ws", "Rain"]


def load_clean_data(path=FILE):
    df = pd.read_csv(path)

    # Remove hidden spaces in the column names (" RH" -> "RH")
    df.columns = df.columns.str.strip()

    # Keep only real days: junk rows (titles, repeated header)
    day_as_number = pd.to_numeric(df["day"], errors="coerce")
    df = df[day_as_number.notna()].copy()

    # Convert the columns we need from text to numbers
    for col in NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Rebuild the row numbers (removing rows left holes)
    df = df.reset_index(drop=True)

    # Add the region: first 122 days = Bejaia, the rest = Sidi Bel-Abbes
    if len(df) == 244:
        df["region"] = "Bejaia"
        df.loc[122:, "region"] = "Sidi Bel-Abbes"

    return df


# The simulation functions

GRID = 32
BASE_CHANCE = 0.25   # normal chance to spread to a neighbor (no wind, dry air)
STEPS = 10              # number of turns per fire (so 11 pictures per fire)
HUMIDITY_EFFECT = 0.7   # how strongly humidity slows the fire
N_SEQUENCES = 2000   # how many fires to generate

def make_start_fire():
    # Empty grid: 0 = not burning, 1 = burning
    grid = np.zeros((GRID, GRID), dtype=np.uint8)

    # Start with 1 to 3 burning squares near the middle
    n_cells = np.random.randint(1, 4)
    for _ in range(n_cells):
        y = np.random.randint(GRID // 2 - 3, GRID // 2 + 3)   # row
        x = np.random.randint(GRID // 2 - 3, GRID // 2 + 3)   # column
        grid[y, x] = 1

    return grid

def spread_one_turn(fire, wind_x, wind_y, humidity):
    new_fire = fire.copy()   # squares that are already burning stay burning

    # The 4 directions: up, down, left, right
    for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:

        # Does this direction match the wind? (positive = same direction)
        match = dx * wind_x + dy * wind_y

        # Spread chance in this direction
        chance = BASE_CHANCE * (1 + match) * (1 - humidity)
        chance = min(max(chance, 0.0), 1.0)   # keep it between 0 and 1

        # Slide the grid: each square now says "was my neighbor burning?"
        neighbor_burning = np.roll(fire, shift=(dy, dx), axis=(0, 1))

        # Erase the part that wrapped around the edge
        if dy == 1:
            neighbor_burning[0, :] = 0
        if dy == -1:
            neighbor_burning[-1, :] = 0
        if dx == 1:
            neighbor_burning[:, 0] = 0
        if dx == -1:
            neighbor_burning[:, -1] = 0

        # Roll the dice for every square
        dice = np.random.rand(GRID, GRID)

        # A square catches fire if its neighbor burns AND the dice are lucky
        catches_fire = (neighbor_burning == 1) & (dice < chance)
        new_fire[catches_fire] = 1

    return new_fire

def make_one_fire(df):
    # 1. Pick one real day from the Algerian dataset
    day = df.sample(1).iloc[0]

    # 2. Convert its weather to the 0-to-1 scale the game uses
    humidity = (day["RH"] / 100) * HUMIDITY_EFFECT
    strength = day["Ws"] / df["Ws"].max()

    # 3. Wind direction: random (not in the dataset)
    angle = np.random.uniform(0, 2 * np.pi)
    wind_x = strength * np.cos(angle)
    wind_y = strength * np.sin(angle)

    # 4. Start a fire and spread it for STEPS turns, keeping every picture
    fire = make_start_fire()
    pictures = [fire]
    for _ in range(STEPS):
        fire = spread_one_turn(fire, wind_x, wind_y, humidity)
        pictures.append(fire)

    # pictures: (STEPS + 1, GRID, GRID)   conditions: [wind_x, wind_y, humidity]
    return np.array(pictures), np.array([wind_x, wind_y, humidity])

def make_dataset(df, n):
    all_pictures = []
    all_conditions = []
    for _ in range(n):
        pictures, conditions = make_one_fire(df)
        all_pictures.append(pictures)
        all_conditions.append(conditions)
    return np.array(all_pictures), np.array(all_conditions)

if __name__ == "__main__":
    import os
    import matplotlib.pyplot as plt

    np.random.seed(42)   # same random numbers every run

    df = load_clean_data()
    print("Weather table:", df.shape)

    print("Generating fires...")
    pictures, conditions = make_dataset(df, N_SEQUENCES)

    print("pictures shape  :", pictures.shape)     # (2000, 11, 32, 32)
    print("conditions shape:", conditions.shape)   # (2000, 3)
    print("Burning squares at turn 0 (average) :", pictures[:, 0].sum(axis=(1, 2)).mean())
    print("Burning squares at turn 10 (average):", pictures[:, -1].sum(axis=(1, 2)).mean())

    # Save the data for the training script
    np.savez_compressed("data/fire_data.npz", pictures=pictures, conditions=conditions)
    print("Saved: data/fire_data.npz")

    # Save a preview picture of the first fire
    os.makedirs("outputs", exist_ok=True)
    fig, axes = plt.subplots(1, 5, figsize=(12, 3))
    for ax, t in zip(axes, [0, 2, 5, 8, STEPS]):
        ax.imshow(pictures[0, t], cmap="hot", vmin=0, vmax=1)
        ax.set_title(f"turn {t}")
        ax.axis("off")
    plt.savefig("outputs/example_fire.png", dpi=100, bbox_inches="tight")
    print("Saved: outputs/example_fire.png")