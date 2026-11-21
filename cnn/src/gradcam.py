"""
Grad-CAM: localise the fire inside an image.

The dataset only has image-level labels (fire / no fire), with no pixel
masks, so we cannot train a true segmentation network. Grad-CAM shows
which regions of the last convolutional layer drove the "fire"
prediction. Thresholding that heatmap gives an approximate fire mask
(weakly-supervised segmentation).

Usage (builds a figure of examples from the test set, for the report):
    python -m src.gradcam --weights models/best_efficientnet_b0.pt --n 8
"""

import argparse
import random
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from src import config
from src.dataset import get_eval_transform
from src.model import get_gradcam_target_layer, load_checkpoint


def compute_gradcam(model, model_name: str, input_tensor: torch.Tensor) -> np.ndarray:
    """
    Compute the Grad-CAM heatmap for the "fire" logit.

    input_tensor : (1, 3, H, W) normalised image
    returns      : (H, W) float array in [0, 1]
    """
    target_layer = get_gradcam_target_layer(model, model_name)
    with GradCAM(model=model, target_layers=[target_layer]) as cam:
        # The model has a single output: index 0 is the fire logit
        heatmap = cam(input_tensor=input_tensor, targets=[ClassifierOutputTarget(0)])
    return heatmap[0]


def heatmap_to_mask(heatmap: np.ndarray, out_size: tuple[int, int],
                    threshold: float = config.GRADCAM_MASK_THRESHOLD) -> np.ndarray:
    """
    Turn a heatmap into a binary fire mask.

    out_size : (width, height) of the output mask
    returns  : uint8 array (height, width), 1 = burning, 0 = not burning
    """
    resized = cv2.resize(heatmap, out_size, interpolation=cv2.INTER_LINEAR)
    return (resized >= threshold).astype(np.uint8)


def overlay_heatmap(image: Image.Image, heatmap: np.ndarray) -> np.ndarray:
    """Overlay the heatmap on the original RGB image. Returns a uint8 RGB array."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    resized = cv2.resize(heatmap, (rgb.shape[1], rgb.shape[0]))
    return show_cam_on_image(rgb, resized, use_rgb=True)


def make_examples_figure(weights: Path, n: int, out_path: Path) -> None:
    """Pick n random test images (half fire, half no fire) and plot image / Grad-CAM / mask."""
    model, ckpt = load_checkpoint(weights)
    name = ckpt["model_name"]
    transform = get_eval_transform(ckpt["img_size"])

    fire = list((config.TEST_DIR / "wildfire").glob("*"))
    nofire = list((config.TEST_DIR / "nowildfire").glob("*"))
    random.seed(config.SEED)
    samples = random.sample(fire, n - n // 2) + random.sample(nofire, n // 2)

    fig, axes = plt.subplots(n, 3, figsize=(9, 3 * n))
    for row, path in zip(np.atleast_2d(axes), samples):
        image = Image.open(path).convert("RGB")
        tensor = transform(image).unsqueeze(0).to(config.DEVICE)
        with torch.no_grad():
            prob = torch.sigmoid(model(tensor)).item()
        heatmap = compute_gradcam(model, name, tensor)
        mask = heatmap_to_mask(heatmap, image.size)

        row[0].imshow(image)
        row[0].set_title(f"{path.parent.name}\nP(fire) = {prob:.2f}", fontsize=9)
        row[1].imshow(overlay_heatmap(image, heatmap))
        row[1].set_title("Grad-CAM", fontsize=9)
        row[2].imshow(mask, cmap="hot")
        row[2].set_title("Fire mask", fontsize=9)
        for ax in row:
            ax.axis("off")

    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"Figure saved: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", type=Path, default=config.BEST_MODEL_PATH)
    parser.add_argument("--n", type=int, default=8, help="number of examples")
    args = parser.parse_args()

    config.ensure_dirs()
    make_examples_figure(args.weights, args.n, config.RESULTS_DIR / "gradcam_examples.png")


if __name__ == "__main__":
    main()
