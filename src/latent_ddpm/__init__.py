"""Compact VAE latent diffusion package."""

from .config import DataConfig, DiffusionConfig, ExperimentConfig, TrainingConfig, VAEConfig

__version__ = "1.0.0"

__all__ = [
    "DataConfig",
    "DiffusionConfig",
    "ExperimentConfig",
    "TrainingConfig",
    "VAEConfig",
    "__version__",
]
