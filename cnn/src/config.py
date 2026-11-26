"""
Central configuration: paths and hyper-parameters.

Every script imports its default values from here, so this is the only
file to edit to change the experiment setup.
"""

from pathlib import Path

import torch

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
TRAIN_DIR = DATA_DIR / "train"
VALID_DIR = DATA_DIR / "valid"
TEST_DIR = DATA_DIR / "test"

MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"


def best_model_path(model_name: str) -> Path:
    """Each architecture gets its own checkpoint, e.g. models/best_efficientnet_b0.pt."""
    return MODELS_DIR / f"best_{model_name}.pt"


# --------------------------------------------------------------------------- #
# Classes
# torchvision ImageFolder sorts folder names alphabetically:
#   "nowildfire" -> 0, "wildfire" -> 1   (fire is the positive class)
# An image is "wildfire" when its mask contains at least one active-fire pixel.
# --------------------------------------------------------------------------- #
CLASS_NAMES = ["nowildfire", "wildfire"]
FIRE_CLASS_IDX = 1

# --------------------------------------------------------------------------- #
# Hyper-parameters
# --------------------------------------------------------------------------- #
IMG_SIZE = 384          # Sentinel-2 chips are 512 px; fires are small, so keep a high resolution
BATCH_SIZE = 16
EPOCHS = 10
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4
EARLY_STOPPING_PATIENCE = 4
NUM_WORKERS = 2          # set to 0 on Windows if you get DataLoader errors
SEED = 42

# Default architecture: "baseline" | "efficientnet_b0" | "resnet50"
MODEL_NAME = "efficientnet_b0"

# Checkpoint used by default for evaluation / prediction
BEST_MODEL_PATH = best_model_path(MODEL_NAME)

# Decision threshold on P(fire). A lower value gives higher recall
# (fewer missed fires) at the cost of more false alarms.
FIRE_THRESHOLD = 0.5

# ImageNet normalisation (required by the pre-trained backbones)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def ensure_dirs() -> None:
    """Create output folders if they do not exist yet."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
