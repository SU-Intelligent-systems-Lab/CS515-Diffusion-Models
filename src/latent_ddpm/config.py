"""Typed dataclass configuration objects used by the project."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(slots=True)
class DataConfig:
    """Configuration for dataset loading and image preprocessing."""

    dataset: str = "cifar10"
    root: str = "./data"
    image_size: int = 64
    num_workers: int = 2
    pin_memory: bool = True
    image_folder_train: str = ""
    image_folder_eval: str = ""
    val_split: float = 0.1     # fraction of training set held out for validation


@dataclass(slots=True)
class AutoencoderConfig:
    """Configuration for the compact convolutional autoencoder."""

    in_channels: int = 3
    base_channels: int = 64
    channel_multipliers: tuple[int, ...] = (1, 2, 4)
    latent_channels: int = 4
    dropout: float = 0.0


@dataclass(slots=True)
class DiffusionConfig:
    """Configuration for the latent denoising model and DDPM scheduler."""

    latent_channels: int = 4
    base_channels: int = 96
    channel_multipliers: tuple[int, ...] = (1, 2, 2)
    num_res_blocks: int = 2
    timesteps: int = 500
    beta_start: float = 1e-4
    beta_end: float = 2e-2


@dataclass(slots=True)
class TrainingConfig:
    """Optimization and checkpointing settings."""

    seed: int = 42
    batch_size: int = 64
    epochs: int = 20
    learning_rate: float = 2e-4
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    mixed_precision: bool = True
    device: str = "cuda"
    log_every: int = 50
    save_every: int = 5
    output_dir: str = "./outputs"
    ema_decay: float = 0.999
    min_learning_rate: float = 2e-5
    patience: int = 0           # early stopping: epochs without val improvement (0 = disabled)


def ensure_output_dir(path: str) -> Path:
    """Create and return the output directory path."""

    output_path = Path(path)
    output_path.mkdir(parents=True, exist_ok=True)
    return output_path


def dataclass_to_dict(config: object) -> dict:
    """Convert a dataclass instance into a JSON-serializable dictionary."""

    return asdict(config)
