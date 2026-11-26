"""
Train a CNN fire detector.

Usage:
    python -m src.train --model efficientnet_b0
    python -m src.train --model baseline --lr 1e-3

Output:
    models/best_<model>.pt               best weights (highest validation F1)
    results/history_<model>.json         loss / metrics per epoch
    results/training_curves_<model>.png  learning curves
"""

import argparse
import json
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from tqdm import tqdm

from src import config
from src.dataset import make_loader
from src.model import AVAILABLE_MODELS, build_model, save_checkpoint


def set_seed(seed: int) -> None:
    """Make runs reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, criterion, optimizer=None, threshold=config.FIRE_THRESHOLD):
    """
    Run one pass over a loader.
    Trains if an optimizer is given, otherwise only evaluates.
    Returns a dict with loss, accuracy, precision, recall and F1.
    """
    training = optimizer is not None
    model.train(training)

    total_loss, all_labels, all_preds = 0.0, [], []
    with torch.set_grad_enabled(training):
        for images, labels in tqdm(loader, desc="train" if training else "valid", leave=False):
            images = images.to(config.DEVICE, non_blocking=True)
            labels = labels.float().unsqueeze(1).to(config.DEVICE, non_blocking=True)

            logits = model(images)
            loss = criterion(logits, labels)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            preds = (torch.sigmoid(logits) >= threshold).long()
            all_labels.extend(labels.long().cpu().flatten().tolist())
            all_preds.extend(preds.cpu().flatten().tolist())

    return {
        "loss": total_loss / len(loader.dataset),
        "accuracy": accuracy_score(all_labels, all_preds),
        "precision": precision_score(all_labels, all_preds, zero_division=0),
        "recall": recall_score(all_labels, all_preds, zero_division=0),
        "f1": f1_score(all_labels, all_preds, zero_division=0),
    }


def plot_history(history: dict, model_name: str) -> None:
    """Save loss and F1 curves for the report."""
    epochs = range(1, len(history["train"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, metric in zip(axes, ["loss", "f1"]):
        ax.plot(epochs, [h[metric] for h in history["train"]], label="train")
        ax.plot(epochs, [h[metric] for h in history["valid"]], label="valid")
        ax.set_xlabel("epoch")
        ax.set_title(metric.upper())
        ax.legend()
        ax.grid(alpha=0.3)
    fig.suptitle(f"Training curves — {model_name}")
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / f"training_curves_{model_name}.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=config.MODEL_NAME, choices=AVAILABLE_MODELS)
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    parser.add_argument("--patience", type=int, default=config.EARLY_STOPPING_PATIENCE)
    parser.add_argument("--num-workers", type=int, default=config.NUM_WORKERS)
    parser.add_argument("--img-size", type=int, default=config.IMG_SIZE,
                        help="input resolution in pixels")
    parser.add_argument("--output", type=Path, default=None,
                        help="checkpoint path (default: models/best_<model>.pt)")
    args = parser.parse_args()

    output = args.output or config.best_model_path(args.model)
    set_seed(config.SEED)
    config.ensure_dirs()
    print(f"Device: {config.DEVICE} | Model: {args.model} | Image size: {args.img_size}")

    train_loader = make_loader(config.TRAIN_DIR, True, args.batch_size, args.img_size, args.num_workers)
    valid_loader = make_loader(config.VALID_DIR, False, args.batch_size, args.img_size, args.num_workers)
    print(f"Train: {len(train_loader.dataset)} images | Valid: {len(valid_loader.dataset)} images")

    # The classes are imbalanced (fewer fire images): weight the fire class
    # by n_nofire / n_fire so that missing a fire costs as much as a false alarm.
    targets = torch.tensor(train_loader.dataset.targets)
    n_fire = int((targets == config.FIRE_CLASS_IDX).sum())
    n_nofire = len(targets) - n_fire
    pos_weight = torch.tensor([n_nofire / max(n_fire, 1)], device=config.DEVICE)
    print(f"Fire images: {n_fire} | No-fire images: {n_nofire} | pos_weight = {pos_weight.item():.2f}")

    model = build_model(args.model).to(config.DEVICE)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=config.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    history = {"train": [], "valid": []}
    best_f1, epochs_without_improvement = -1.0, 0

    for epoch in range(1, args.epochs + 1):
        start = time.time()
        train_m = run_epoch(model, train_loader, criterion, optimizer)
        valid_m = run_epoch(model, valid_loader, criterion)
        scheduler.step()

        history["train"].append(train_m)
        history["valid"].append(valid_m)
        print(f"Epoch {epoch:02d}/{args.epochs} ({time.time() - start:.0f}s) | "
              f"train loss {train_m['loss']:.4f} f1 {train_m['f1']:.4f} | "
              f"valid loss {valid_m['loss']:.4f} f1 {valid_m['f1']:.4f} "
              f"recall {valid_m['recall']:.4f}")

        # Keep the best model according to validation F1
        if valid_m["f1"] > best_f1:
            best_f1, epochs_without_improvement = valid_m["f1"], 0
            save_checkpoint(model, args.model, output, img_size=args.img_size,
                            epoch=epoch, valid_metrics=valid_m)
            print(f"  -> new best model saved (valid F1 = {best_f1:.4f})")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f"Early stopping: no improvement for {args.patience} epochs.")
                break

    with open(config.RESULTS_DIR / f"history_{args.model}.json", "w") as f:
        json.dump(history, f, indent=2)
    plot_history(history, args.model)
    print(f"Done. Best valid F1 = {best_f1:.4f} | weights: {output}")


if __name__ == "__main__":
    main()
