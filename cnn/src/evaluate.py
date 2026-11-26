"""
Evaluate a trained model on the test set.

Usage:
    python -m src.evaluate --weights models/best_efficientnet_b0.pt
    python -m src.evaluate --analyst-only    # only the 233 hand-labelled test chips

Output (in results/):
    metrics_<model>.json           accuracy, precision, recall, F1, AUC
    confusion_matrix_<model>.png
    roc_curve_<model>.png
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score,
                             roc_curve)
from tqdm import tqdm

from src import config
from src.dataset import make_loader
from src.model import load_checkpoint


@torch.no_grad()
def predict_loader(model, loader) -> tuple[np.ndarray, np.ndarray]:
    """Return (true labels, predicted fire probabilities) for a whole loader."""
    labels, probs = [], []
    for images, y in tqdm(loader, desc="Testing"):
        logits = model(images.to(config.DEVICE))
        probs.append(torch.sigmoid(logits).cpu().flatten().numpy())
        labels.append(y.numpy())
    return np.concatenate(labels), np.concatenate(probs)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "auc": roc_auc_score(y_true, y_prob),
    }


def plot_confusion_matrix(y_true, y_pred, model_name: str) -> None:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Oranges",
                xticklabels=config.CLASS_NAMES, yticklabels=config.CLASS_NAMES, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion matrix — {model_name}")
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / f"confusion_matrix_{model_name}.png", dpi=150)
    plt.close(fig)


def plot_roc(y_true, y_prob, auc: float, model_name: str) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, label=f"AUC = {auc:.4f}")
    ax.plot([0, 1], [0, 1], "--", color="grey")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (recall)")
    ax.set_title(f"ROC curve — {model_name}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / f"roc_curve_{model_name}.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", type=Path, default=config.BEST_MODEL_PATH)
    parser.add_argument("--threshold", type=float, default=config.FIRE_THRESHOLD)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=config.NUM_WORKERS)
    parser.add_argument("--analyst-only", action="store_true",
                        help="evaluate only on the test chips labelled by hand by an analyst")
    args = parser.parse_args()

    config.ensure_dirs()
    model, ckpt = load_checkpoint(args.weights)
    name = ckpt["model_name"]
    loader = make_loader(config.TEST_DIR, False, args.batch_size, ckpt["img_size"], args.num_workers)

    if args.analyst_only:
        # Keep only the chips whose label comes from the analyst review
        with open(config.RESULTS_DIR / "dataset_cleaning.csv", newline="") as f:
            reviewed = {row["file_name"] for row in csv.DictReader(f)
                        if row["reason"] == "analyst label"}
        dataset = loader.dataset
        dataset.samples = [s for s in dataset.samples if Path(s[0]).name in reviewed]
        dataset.imgs = dataset.samples
        dataset.targets = [label for _, label in dataset.samples]
        name = f"{name}_analyst"
        print(f"Analyst-reviewed test chips: {len(dataset.samples)}")

    y_true, y_prob = predict_loader(model, loader)
    metrics = compute_metrics(y_true, y_prob, args.threshold)
    y_pred = (y_prob >= args.threshold).astype(int)

    print(classification_report(y_true, y_pred, target_names=config.CLASS_NAMES, digits=4))
    print(json.dumps(metrics, indent=2))

    with open(config.RESULTS_DIR / f"metrics_{name}.json", "w") as f:
        json.dump(metrics, f, indent=2)
    plot_confusion_matrix(y_true, y_pred, name)
    plot_roc(y_true, y_prob, metrics["auc"], name)
    print(f"Results saved in {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
