"""
Test the trained LSTM on fires it has never seen, and compare it with a
lazy baseline that just copies the last page.
Run from the lstm folder:  python src/evaluate.py
"""

import os

import numpy as np
import torch
import matplotlib.pyplot as plt

from lstm_model import FireConvLSTM
from train_lstm import load_data, split_by_fire, make_index, get_sample, MODEL_FILE

THRESHOLDS = [0.1, 0.2, 0.3, 0.4, 0.5]   # cut-offs we try to turn probabilities into fire / no fire


def predict_all(model, pictures, conditions, index, device, batch_size=256):
    """Run the model on many flashcards. Returns: last pages, real next pages, probabilities."""
    model.eval()
    lasts, truths, probs = [], [], []

    with torch.no_grad():   # no learning, only guessing
        for start in range(0, len(index), batch_size):
            chunk = index[start:start + batch_size]
            samples = [get_sample(pictures, conditions, i, t) for i, t in chunk]
            xs = np.stack([s[0] for s in samples])   # (batch, 3, 4, 32, 32)
            ys = np.stack([s[1] for s in samples])   # (batch, 1, 32, 32)

            scores = model(torch.from_numpy(xs).to(device))
            p = torch.sigmoid(scores).cpu().numpy()  # raw scores -> probabilities

            lasts.append(xs[:, -1, 0])   # the last page the model saw (fire sheet)
            truths.append(ys[:, 0])      # the real next page
            probs.append(p[:, 0])        # the model's probabilities

    return np.concatenate(lasts), np.concatenate(truths), np.concatenate(probs)


def page_scores(pred, truth):
    """IoU and F1 on the whole page."""
    pred = pred.astype(bool)
    truth = truth.astype(bool)
    tp = (pred & truth).sum()     # fire squares we got right
    fp = (pred & ~truth).sum()    # false alarms
    fn = (~pred & truth).sum()    # fire squares we missed
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 1.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 1.0
    return iou, f1


def new_square_scores(pred, truth, last):
    """Scores only on the squares that were EMPTY on the last page (where fire can spread)."""
    empty = (last == 0)
    p = pred[empty].astype(bool)
    t = truth[empty].astype(bool)
    tp = (p & t).sum()
    fp = (p & ~t).sum()
    fn = (~p & t).sum()
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    return precision, recall, f1


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # --- Load data and the trained model ---
    pictures, conditions = load_data()
    n_fires, n_turns = pictures.shape[0], pictures.shape[1]
    _, val_ids, test_ids = split_by_fire(n_fires)

    model = FireConvLSTM().to(device)
    model.load_state_dict(torch.load(MODEL_FILE, map_location=device))

    # --- Choose the threshold on the VALIDATION fires (never on the test fires) ---
    val_last, val_truth, val_probs = predict_all(
        model, pictures, conditions, make_index(val_ids, n_turns), device)

    best_threshold = max(
        THRESHOLDS,
        key=lambda th: new_square_scores(val_probs >= th, val_truth, val_last)[2])
    print("Threshold chosen on validation:", best_threshold)

    # --- The final exam on the TEST fires ---
    test_last, test_truth, test_probs = predict_all(
        model, pictures, conditions, make_index(test_ids, n_turns), device)
    print("Test flashcards:", len(test_truth))

    model_pred = test_probs >= best_threshold
    copy_pred = test_last   # the lazy baseline: copy the last page

    print("\n=== Whole page ===")
    for name, pred in [("Copy last page", copy_pred), ("ConvLSTM", model_pred)]:
        iou, f1 = page_scores(pred, test_truth)
        print(f"{name:15s} IoU {iou:.3f} | F1 {f1:.3f}")

    print("\n=== New squares only (empty on the last page) ===")
    for name, pred in [("Copy last page", copy_pred), ("ConvLSTM", model_pred)]:
        pr, rc, f1 = new_square_scores(pred, test_truth, test_last)
        print(f"{name:15s} precision {pr:.3f} | recall {rc:.3f} | F1 {f1:.3f}")

    print("\nConvLSTM new-square F1 for each threshold (test fires):")
    for th in THRESHOLDS:
        _, _, f1 = new_square_scores(test_probs >= th, test_truth, test_last)
        print(f"  threshold {th}: F1 {f1:.3f}")

    # --- Pictures: 4 examples where the fire really spread ---
    os.makedirs("outputs", exist_ok=True)
    rng = np.random.default_rng(0)
    spread = np.where(((test_truth == 1) & (test_last == 0)).sum(axis=(1, 2)) > 5)[0]
    chosen = rng.choice(spread, size=4, replace=False)

    fig, axes = plt.subplots(4, 4, figsize=(10, 10))
    titles = ["last page", "real next page", "model probabilities", "model prediction"]
    for row, k in enumerate(chosen):
        images = [test_last[k], test_truth[k], test_probs[k], model_pred[k]]
        for col, image in enumerate(images):
            axes[row, col].imshow(image, cmap="hot", vmin=0, vmax=1)
            axes[row, col].axis("off")
            if row == 0:
                axes[row, col].set_title(titles[col], fontsize=9)
    plt.savefig("outputs/test_examples.png", dpi=100, bbox_inches="tight")
    print("\nSaved: outputs/test_examples.png")