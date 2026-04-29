"""Dataset download and dataloader helpers."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import datasets, transforms

from .config import DataConfig


class _RepeatIfGrayscale:
    """Expand single-channel tensors to 3-channel RGB.

    Defined as a top-level callable (not a lambda) so it remains picklable
    under Python 3.14's forkserver multiprocessing used by DataLoader workers.
    """

    def __call__(self, tensor):  # type: ignore[override]
        return tensor.repeat(3, 1, 1) if tensor.shape[0] == 1 else tensor


def build_transforms(image_size: int) -> transforms.Compose:
    """Create the shared image preprocessing pipeline."""

    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            _RepeatIfGrayscale(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
    )


def _make_dataset(config: DataConfig, train: bool, download: bool = False) -> Dataset:
    """Instantiate a dataset object for the requested split."""

    transform = build_transforms(config.image_size)
    if config.dataset == "cifar10":
        return datasets.CIFAR10(root=config.root, train=train, transform=transform, download=download)
    if config.dataset == "fashion_mnist":
        return datasets.FashionMNIST(root=config.root, train=train, transform=transform, download=download)
    if config.dataset == "imagefolder":
        folder = config.image_folder_train if train else (config.image_folder_eval or config.image_folder_train)
        return datasets.ImageFolder(root=folder, transform=transform)
    raise ValueError(f"Unsupported dataset: {config.dataset}")


def download_dataset(config: DataConfig) -> None:
    """Download a supported dataset into the configured root directory."""

    Path(config.root).mkdir(parents=True, exist_ok=True)
    if config.dataset == "imagefolder":
        Path(config.image_folder_train).mkdir(parents=True, exist_ok=True)
        return
    _make_dataset(config, train=True, download=True)
    _make_dataset(config, train=False, download=True)


def build_train_val_dataloaders(
    config: DataConfig,
    batch_size: int,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader]:
    """Split the training set into train and val loaders with a fixed seed.

    Uses config.val_split (default 0.1) to determine the validation fraction.
    The split is reproducible: same seed → same partition every run.
    """
    full = _make_dataset(config, train=True)
    n_val   = int(len(full) * config.val_split)
    n_train = len(full) - n_val
    train_sub, val_sub = random_split(
        full, [n_train, n_val],
        generator=torch.Generator().manual_seed(seed),
    )
    pin = config.pin_memory and torch.cuda.is_available()
    train_loader = DataLoader(
        train_sub, batch_size=batch_size, shuffle=True,
        num_workers=config.num_workers, pin_memory=pin, drop_last=True,
    )
    val_loader = DataLoader(
        val_sub, batch_size=batch_size, shuffle=False,
        num_workers=config.num_workers, pin_memory=pin, drop_last=False,
    )
    return train_loader, val_loader


def build_dataloader(config: DataConfig, batch_size: int, train: bool = True, shuffle: bool = True) -> DataLoader:
    """Build a dataloader for the configured dataset."""

    dataset = _make_dataset(config, train=train)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle if train else False,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory and torch.cuda.is_available(),
        drop_last=train,
    )
