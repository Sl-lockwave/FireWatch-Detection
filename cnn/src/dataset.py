"""
Data loading and augmentation.

The Kaggle dataset already uses the ImageFolder layout:
    data/{train,valid,test}/{nowildfire,wildfire}/*.jpg
so torchvision.datasets.ImageFolder reads it directly.
"""

from pathlib import Path

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from src import config


def get_train_transform(img_size: int = config.IMG_SIZE) -> transforms.Compose:
    """
    Augmentations for training.

    Satellite tiles have no fixed orientation, so vertical flips and
    90° rotations are valid. Colour jitter makes the model robust to
    differences in lighting and sensors.
    """
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(90),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD),
    ])


def get_eval_transform(img_size: int = config.IMG_SIZE) -> transforms.Compose:
    """Deterministic preprocessing for validation, test and inference."""
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD),
    ])


def make_loader(folder: Path, train: bool,
                batch_size: int = config.BATCH_SIZE,
                img_size: int = config.IMG_SIZE,
                num_workers: int = config.NUM_WORKERS) -> DataLoader:
    """Build a DataLoader for one split (train / valid / test)."""
    transform = get_train_transform(img_size) if train else get_eval_transform(img_size)
    dataset = datasets.ImageFolder(folder, transform=transform)

    # Safety check: the positive class must be "wildfire" -> 1
    if dataset.class_to_idx.get("wildfire") != config.FIRE_CLASS_IDX:
        raise ValueError(f"Unexpected class mapping: {dataset.class_to_idx}")

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        num_workers=num_workers,
        pin_memory=config.DEVICE.type == "cuda",
    )


def get_loaders(batch_size: int = config.BATCH_SIZE,
                img_size: int = config.IMG_SIZE,
                num_workers: int = config.NUM_WORKERS):
    """Return (train_loader, valid_loader, test_loader)."""
    return (
        make_loader(config.TRAIN_DIR, True, batch_size, img_size, num_workers),
        make_loader(config.VALID_DIR, False, batch_size, img_size, num_workers),
        make_loader(config.TEST_DIR, False, batch_size, img_size, num_workers),
    )
