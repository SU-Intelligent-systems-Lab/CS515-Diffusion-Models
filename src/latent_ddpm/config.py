"""Typed configuration objects and the recommended CIFAR-10 preset."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any, Literal

DatasetName = Literal["cifar10", "fashion_mnist", "imagefolder"]
DeviceName = Literal["auto", "cpu", "cuda"]
SampleMethod = Literal["ddim", "ddpm"]
ScheduleType = Literal["cosine", "linear"]


def _positive(name: str, value: int | float) -> None:
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")


def _multipliers(value: object) -> tuple[int, ...]:
    if not isinstance(value, (list, tuple)):
        raise TypeError("channel_multipliers must be a list or tuple")
    result = tuple(int(item) for item in value)
    if not result or any(item <= 0 for item in result):
        raise ValueError("channel_multipliers must contain positive integers")
    return result


@dataclass(slots=True)
class DataConfig:
    """Dataset loading and preprocessing settings."""

    dataset: DatasetName = "cifar10"
    root: str = "./data"
    image_size: int = 32
    num_workers: int = 0
    pin_memory: bool = True
    image_folder_train: str = ""
    image_folder_eval: str = ""
    val_split: float = 0.1
    random_flip: bool = True

    def __post_init__(self) -> None:
        _positive("image_size", self.image_size)
        if self.num_workers < 0:
            raise ValueError("num_workers cannot be negative")
        if not 0.0 < self.val_split < 1.0:
            raise ValueError("val_split must be between 0 and 1")
        if self.dataset == "imagefolder" and not self.image_folder_train:
            raise ValueError("image_folder_train is required for imagefolder datasets")

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> DataConfig:
        """Build a config from checkpoint or JSON metadata."""

        return cls(**dict(values))


@dataclass(slots=True)
class VAEConfig:
    """Configuration for the compact KL-regularized VAE."""

    in_channels: int = 3
    base_channels: int = 64
    channel_multipliers: tuple[int, ...] = (1, 2)
    latent_channels: int = 8
    dropout: float = 0.05
    kl_weight: float = 1e-3
    kl_warmup_epochs: int = 20
    l1_weight: float = 0.5
    ssim_weight: float = 0.05

    def __post_init__(self) -> None:
        self.channel_multipliers = _multipliers(self.channel_multipliers)
        for name in ("in_channels", "base_channels", "latent_channels"):
            _positive(name, getattr(self, name))
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if self.kl_warmup_epochs < 0:
            raise ValueError("kl_warmup_epochs cannot be negative")
        if min(self.kl_weight, self.l1_weight, self.ssim_weight) < 0.0:
            raise ValueError("loss weights cannot be negative")

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> VAEConfig:
        """Build a config from checkpoint or JSON metadata."""

        payload = dict(values)
        payload["channel_multipliers"] = _multipliers(payload.get("channel_multipliers", (1, 2)))
        return cls(**payload)


@dataclass(slots=True)
class DiffusionConfig:
    """Configuration for the latent denoising model and scheduler."""

    latent_channels: int = 8
    base_channels: int = 128
    channel_multipliers: tuple[int, ...] = (1, 2, 2)
    num_res_blocks: int = 2
    dropout: float = 0.1
    attention_levels: tuple[int, ...] = (0,)
    attention_heads: int = 4
    mid_attention: bool = True
    num_classes: int = 10
    class_dropout: float = 0.1
    timesteps: int = 1000
    schedule_type: ScheduleType = "cosine"
    beta_start: float = 1e-4
    beta_end: float = 2e-2

    def __post_init__(self) -> None:
        self.channel_multipliers = _multipliers(self.channel_multipliers)
        self.attention_levels = tuple(int(level) for level in self.attention_levels)
        for name in ("latent_channels", "base_channels", "num_res_blocks", "attention_heads", "timesteps"):
            _positive(name, getattr(self, name))
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if not 0.0 <= self.class_dropout < 1.0:
            raise ValueError("class_dropout must be in [0, 1)")
        if self.num_classes < 0:
            raise ValueError("num_classes cannot be negative")
        if any(level < 0 or level >= len(self.channel_multipliers) for level in self.attention_levels):
            raise ValueError("attention_levels contains an invalid UNet level")
        if self.base_channels % self.attention_heads != 0:
            raise ValueError("base_channels must be divisible by attention_heads")
        if not 0.0 < self.beta_start < self.beta_end < 1.0:
            raise ValueError("beta_start and beta_end must satisfy 0 < start < end < 1")

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> DiffusionConfig:
        """Build a config from checkpoint or JSON metadata."""

        payload = dict(values)
        payload["channel_multipliers"] = _multipliers(payload.get("channel_multipliers", (1, 2, 2)))
        payload["attention_levels"] = tuple(int(level) for level in payload.get("attention_levels", ()))
        return cls(**payload)


@dataclass(slots=True)
class TrainingConfig:
    """Optimization, checkpointing, and evaluation settings."""

    seed: int = 42
    batch_size: int = 64
    grad_accum_steps: int = 2
    epochs: int = 500
    learning_rate: float = 2e-4
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    mixed_precision: bool = True
    device: DeviceName = "auto"
    log_every: int = 50
    save_every: int = 25
    eval_every: int = 25
    output_dir: str = "./runs/cifar10"
    ema_decay: float = 0.9999
    min_learning_rate: float = 2e-5
    patience: int = 0
    fid_samples: int = 1024
    sample_grid_n: int = 40
    sample_method: SampleMethod = "ddim"
    sample_steps: int = 100
    guidance_scale: float = 1.75
    final_eval_samples: int = 5000
    keep_epoch_checkpoints: bool = True

    def __post_init__(self) -> None:
        for name in (
            "batch_size",
            "grad_accum_steps",
            "epochs",
            "log_every",
            "save_every",
            "eval_every",
            "fid_samples",
            "sample_grid_n",
            "sample_steps",
            "final_eval_samples",
        ):
            _positive(name, getattr(self, name))
        if self.seed < 0:
            raise ValueError("seed cannot be negative")
        if self.patience < 0:
            raise ValueError("patience cannot be negative")
        if not 0.0 <= self.weight_decay:
            raise ValueError("weight_decay cannot be negative")
        if not 0.0 < self.ema_decay < 1.0:
            raise ValueError("ema_decay must be between 0 and 1")
        _positive("learning_rate", self.learning_rate)
        _positive("min_learning_rate", self.min_learning_rate)
        _positive("grad_clip", self.grad_clip)

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> TrainingConfig:
        """Build a config from checkpoint or JSON metadata."""

        payload = dict(values)
        if payload.get("device") == "cuda":
            payload["device"] = "auto"
        return cls(**payload)


@dataclass(slots=True)
class ExperimentConfig:
    """Complete configuration for one VAE latent diffusion experiment."""

    data: DataConfig
    vae: VAEConfig
    diffusion: DiffusionConfig
    vae_training: TrainingConfig
    diffusion_training: TrainingConfig

    @classmethod
    def cifar10(cls, output_dir: str = "./runs/cifar10") -> ExperimentConfig:
        """Return the final report configuration tuned for an RTX 4050."""

        return cls(
            data=DataConfig(),
            vae=VAEConfig(),
            diffusion=DiffusionConfig(),
            vae_training=TrainingConfig(
                epochs=120,
                learning_rate=1e-4,
                output_dir=output_dir,
                eval_every=10,
                sample_grid_n=16,
            ),
            diffusion_training=TrainingConfig(output_dir=output_dir),
        )


def ensure_output_dir(path: str | Path) -> Path:
    """Create and return an output directory."""

    output_path = Path(path)
    output_path.mkdir(parents=True, exist_ok=True)
    return output_path


def dataclass_to_dict(config: object) -> dict[str, Any]:
    """Convert a dataclass instance into JSON-serializable metadata."""

    if not is_dataclass(config) or isinstance(config, type):
        raise TypeError(f"Expected a dataclass instance, got {type(config).__name__}")
    return asdict(config)
