"""Dataset download and dataloader helpers."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from .config import DataConfig


def build_transforms(image_size: int) -> transforms.Compose:
    """Create the shared image preprocessing pipeline."""

    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Lambda(lambda tensor: tensor.repeat(3, 1, 1) if tensor.shape[0] == 1 else tensor),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
    )


def download_dataset(config: DataConfig) -> None:
    """Download a supported dataset into the configured root directory."""

    root = Path(config.root)
    root.mkdir(parents=True, exist_ok=True)
    transform = build_transforms(config.image_size)

    if config.dataset == "cifar10":
        datasets.CIFAR10(root=root, train=True, download=True, transform=transform)
        datasets.CIFAR10(root=root, train=False, download=True, transform=transform)
        return
    if config.dataset == "fashion_mnist":
        datasets.FashionMNIST(root=root, train=True, download=True, transform=transform)
        datasets.FashionMNIST(root=root, train=False, download=True, transform=transform)
        return
    if config.dataset == "imagefolder":
        Path(config.image_folder_train).mkdir(parents=True, exist_ok=True)
        return
    raise ValueError(f"Unsupported dataset: {config.dataset}")


def build_dataloader(config: DataConfig, batch_size: int, train: bool = True, shuffle: bool = True) -> DataLoader:
    """Build a dataloader for the configured dataset."""

    transform = build_transforms(config.image_size)
    if config.dataset == "cifar10":
        dataset = datasets.CIFAR10(root=config.root, train=train, transform=transform, download=False)
    elif config.dataset == "fashion_mnist":
        dataset = datasets.FashionMNIST(root=config.root, train=train, transform=transform, download=False)
    elif config.dataset == "imagefolder":
        folder = config.image_folder_train if train else (config.image_folder_eval or config.image_folder_train)
        dataset = datasets.ImageFolder(root=folder, transform=transform)
    else:
        raise ValueError(f"Unsupported dataset: {config.dataset}")

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle if train else False,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory and torch.cuda.is_available(),
        drop_last=train,
    )
