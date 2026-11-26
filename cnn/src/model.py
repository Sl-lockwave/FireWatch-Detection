"""
CNN architectures for binary fire detection.

All models output ONE logit per image:
    P(fire) = sigmoid(logit)
which pairs with nn.BCEWithLogitsLoss.

Available models:
    - "baseline"        : small CNN trained from scratch (reference for the report)
    - "efficientnet_b0" : ImageNet pre-trained, fine-tuned (recommended)
    - "resnet50"        : ImageNet pre-trained, fine-tuned
"""

from pathlib import Path

import timm
import torch
import torch.nn as nn

from src import config

AVAILABLE_MODELS = ["baseline", "efficientnet_b0", "resnet50"]


class BaselineCNN(nn.Module):
    """
    Simple CNN built from scratch:
        4 x [Conv3x3 -> BatchNorm -> ReLU -> MaxPool]  then  GAP -> Dropout -> FC

    Input  : (B, 3, H, W)   any size (each block halves H and W)
    Output : (B, 1) logit
    """

    def __init__(self, dropout: float = 0.5):
        super().__init__()

        def block(c_in: int, c_out: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(c_in, c_out, kernel_size=3, padding=1),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(
            block(3, 32),     # H   -> H/2
            block(32, 64),    # H/2 -> H/4
            block(64, 128),   # H/4 -> H/8
            block(128, 256),  # H/8 -> H/16
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(self.features(x)))


def build_model(name: str = config.MODEL_NAME, pretrained: bool = True) -> nn.Module:
    """Create a model by name. Pre-trained models get a new 1-output head."""
    if name == "baseline":
        return BaselineCNN()
    if name in ("efficientnet_b0", "resnet50"):
        return timm.create_model(name, pretrained=pretrained, num_classes=1)
    raise ValueError(f"Unknown model '{name}'. Choose from {AVAILABLE_MODELS}")


def get_gradcam_target_layer(model: nn.Module, name: str) -> nn.Module:
    """
    Return the last convolutional layer, which Grad-CAM needs.
    It is the deepest layer that still has spatial information.
    """
    if name == "baseline":
        return model.features[-1]
    if name == "efficientnet_b0":
        return model.conv_head
    if name == "resnet50":
        return model.layer4[-1]
    raise ValueError(f"Unknown model '{name}'")


def save_checkpoint(model: nn.Module, name: str, path: Path,
                    img_size: int = config.IMG_SIZE, **extra) -> None:
    """Save the weights together with the metadata needed to rebuild the model.
    img_size is stored so that evaluation and prediction resize images the same way."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_name": name,
        "img_size": img_size,
        "state_dict": model.state_dict(),
        **extra,
    }, path)


def load_checkpoint(path: Path = config.BEST_MODEL_PATH,
                    device: torch.device = config.DEVICE) -> tuple[nn.Module, dict]:
    """Load a checkpoint saved by save_checkpoint(). Returns (model in eval mode, checkpoint)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["model_name"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt
