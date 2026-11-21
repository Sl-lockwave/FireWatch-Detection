"""
Training script for the LSTM.
  Part 1: preparing the data 
  Part 2: training the model
Run from the lstm folder:  python src/train_lstm.py
"""

import os

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt

from lstm_model import FireConvLSTM

DATA_FILE = "data/fire_data.npz"
MODEL_FILE = "outputs/lstm_model.pt"
INPUT_LEN = 3         # how many past pictures the model sees
SEED = 42

BATCH_SIZE = 32       # flashcards used for one adjustment
EPOCHS = 15           # full passes through the training flashcards
LEARNING_RATE = 1e-3  # size of each adjustment


def load_data(path=DATA_FILE):
    data = np.load(path)
    return data["pictures"], data["conditions"]



def split_by_fire(n_fires, seed=SEED):
    # Shuffle the fire numbers, then cut: 70% train, 15% validation, 15% test
    rng = np.random.default_rng(seed)
    ids = rng.permutation(n_fires)
    n_train = int(0.70 * n_fires)
    n_val = int(0.15 * n_fires)
    return ids[:n_train], ids[n_train:n_train + n_val], ids[n_train + n_val:]


def make_index(fire_ids, n_turns, input_len=INPUT_LEN):
    # List of (fire number, turn to predict). Turn t is predicted from t-3, t-2, t-1.
    return [(i, t) for i in fire_ids for t in range(input_len, n_turns)]


def get_sample(pictures, conditions, i, t, input_len=INPUT_LEN):
    # The past pictures of fire i: shape (input_len, height, width)
    past = pictures[i, t - input_len:t]
    h, w = past.shape[1], past.shape[2]

    # x has 4 channels per time step: the fire + wind_x + wind_y + humidity
    x = np.zeros((input_len, 4, h, w), dtype=np.float32)
    x[:, 0] = past
    x[:, 1:] = conditions[i][None, :, None, None]   # constant pictures

    # y is the next picture, the answer the model must guess
    y = pictures[i, t][None].astype(np.float32)     # shape (1, height, width)
    return x, y


class FireDataset(Dataset):
    """Gives the DataLoader one flashcard at a time."""

    def __init__(self, pictures, conditions, index):
        self.pictures = pictures
        self.conditions = conditions
        self.index = index   # list of (fire number, turn to predict)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, k):
        i, t = self.index[k]
        x, y = get_sample(self.pictures, self.conditions, i, t)
        return torch.from_numpy(x), torch.from_numpy(y)


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    """One pass through the loader. Trains if an optimizer is given, else only checks."""
    training = optimizer is not None
    model.train() if training else model.eval()

    total_loss = 0.0
    with torch.set_grad_enabled(training):
        for x, y in loader:                  # 1. take a batch of flashcards
            x, y = x.to(device), y.to(device)

            scores = model(x)                # 2. the model guesses
            loss = loss_fn(scores, y)        # 3. measure how wrong it was

            if training:
                optimizer.zero_grad()        # clear the blame from the last batch
                loss.backward()              # 4. backpropagation: who is to blame?
                optimizer.step()             # 5. adjust the numbers a tiny bit

            total_loss += loss.item() * x.size(0)

    return total_loss / len(loader.dataset)  # average loss per flashcard


if __name__ == "__main__":
    torch.manual_seed(SEED)

    # --- Prepare the flashcards ---
    pictures, conditions = load_data()
    n_fires, n_turns = pictures.shape[0], pictures.shape[1]

    train_ids, val_ids, test_ids = split_by_fire(n_fires)
    print("Fires -> train:", len(train_ids), "| val:", len(val_ids), "| test:", len(test_ids))

    train_data = FireDataset(pictures, conditions, make_index(train_ids, n_turns))
    val_data = FireDataset(pictures, conditions, make_index(val_ids, n_turns))
    print("Flashcards -> train:", len(train_data), "| val:", len(val_data))

    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=BATCH_SIZE)

    # --- Model, loss and optimizer ---
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Training on:", device)

    model = FireConvLSTM().to(device)
    loss_fn = nn.BCEWithLogitsLoss()   # sigmoid + binary cross-entropy in one
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # --- Training loop ---
    os.makedirs("outputs", exist_ok=True)
    best_val_loss = float("inf")
    train_losses, val_losses = [], []

    for epoch in range(1, EPOCHS + 1):
        train_loss = run_epoch(model, train_loader, loss_fn, device, optimizer)
        val_loss = run_epoch(model, val_loader, loss_fn, device)
        train_losses.append(train_loss)
        val_losses.append(val_loss)

        message = f"Epoch {epoch:2d}/{EPOCHS} | train loss {train_loss:.4f} | val loss {val_loss:.4f}"

        # Keep the model of the epoch with the lowest validation loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), MODEL_FILE)
            message += "  <- best so far, saved"
        print(message)

    # --- Save the loss curves (useful for the report) ---
    plt.plot(train_losses, label="train")
    plt.plot(val_losses, label="validation")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.legend()
    plt.savefig("outputs/loss_curve.png", dpi=100, bbox_inches="tight")
    print("Saved:", MODEL_FILE, "and outputs/loss_curve.png")