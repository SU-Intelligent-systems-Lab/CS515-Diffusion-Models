"""Metrics and plotting helpers for the VAE latent diffusion pipeline."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch import Tensor, nn

matplotlib.use("Agg")

try:
    from torchmetrics.image import StructuralSimilarityIndexMeasure
    from torchmetrics.image.fid import FrechetInceptionDistance
    from torchmetrics.image.inception import InceptionScore

    _HAS_TORCHMETRICS = True
except ImportError:
    _HAS_TORCHMETRICS = False


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    """Return trainable or total parameter count."""

    if trainable_only:
        return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return sum(parameter.numel() for parameter in model.parameters())


def compute_flops(model: nn.Module, *example_inputs: Tensor) -> int | None:
    """Estimate forward FLOPs when PyTorch's flop counter is available."""

    try:
        from torch.utils.flop_counter import FlopCounterMode
    except ImportError:
        return None

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            counter = FlopCounterMode(display=False)
            with counter:
                model(*example_inputs)
        return counter.get_total_flops()
    finally:
        model.train(was_training)


def format_number(value: int | None) -> str:
    """Format a large integer with K/M/G suffixes."""

    if value is None:
        return "N/A"
    if value >= 1_000_000_000:
        return f"{value / 1e9:.2f} G"
    if value >= 1_000_000:
        return f"{value / 1e6:.2f} M"
    if value >= 1_000:
        return f"{value / 1e3:.2f} K"
    return str(value)


def psnr(recon: Tensor, target: Tensor, max_val: float = 2.0) -> float:
    """PSNR in dB for tensors normalized to [-1, 1]."""

    mse = F.mse_loss(recon.detach().float(), target.detach().float()).item()
    if mse == 0.0:
        return float("inf")
    return 20.0 * math.log10(max_val) - 10.0 * math.log10(mse)


def build_ssim_metric(device: torch.device | None = None) -> nn.Module | None:
    """Create an SSIM metric for tensors in [-1, 1]."""

    if not _HAS_TORCHMETRICS:
        return None
    metric = StructuralSimilarityIndexMeasure(data_range=2.0)
    return metric.to(device) if device is not None else metric


def ssim(recon: Tensor, target: Tensor, metric: nn.Module | None = None) -> float:
    """SSIM for tensors in [-1, 1], or NaN when torchmetrics is unavailable."""

    if not _HAS_TORCHMETRICS:
        return float("nan")
    metric = metric if metric is not None else StructuralSimilarityIndexMeasure(data_range=2.0)
    return metric(recon.detach().float(), target.detach().float()).item()


def _to_uint8_inception(images: Tensor, size: int = 299) -> Tensor:
    """Convert [-1, 1] NCHW images to uint8 InceptionV3 inputs."""

    images = (images.clamp(-1.0, 1.0) + 1.0) / 2.0
    if images.shape[-2:] != (size, size):
        images = F.interpolate(images, size=(size, size), mode="bilinear", align_corners=False)
    images = (images * 255.0).clamp(0, 255).to(torch.uint8)
    if images.shape[1] == 1:
        images = images.repeat(1, 3, 1, 1)
    return images


def compute_fid(real_images: Tensor, fake_images: Tensor, device: torch.device, inception_batch: int = 64) -> float:
    """Frechet Inception Distance; lower is better."""

    if not _HAS_TORCHMETRICS:
        return float("nan")
    metric = FrechetInceptionDistance(feature=2048, reset_real_features=True).to(device)
    for start in range(0, len(real_images), inception_batch):
        metric.update(_to_uint8_inception(real_images[start : start + inception_batch]).to(device), real=True)
    for start in range(0, len(fake_images), inception_batch):
        metric.update(_to_uint8_inception(fake_images[start : start + inception_batch]).to(device), real=False)
    return metric.compute().item()


def compute_inception_score(fake_images: Tensor, device: torch.device, inception_batch: int = 64) -> tuple[float, float]:
    """Inception Score as mean and standard deviation."""

    if not _HAS_TORCHMETRICS:
        return float("nan"), float("nan")
    metric = InceptionScore(feature="logits_unbiased").to(device)
    for start in range(0, len(fake_images), inception_batch):
        metric.update(_to_uint8_inception(fake_images[start : start + inception_batch]).to(device))
    mean, std = metric.compute()
    return mean.item(), std.item()


def _moving_avg(values: list[float], width: int) -> list[float]:
    result = []
    for index in range(len(values)):
        lo = max(0, index - width // 2)
        hi = min(len(values), lo + width)
        result.append(sum(values[lo:hi]) / (hi - lo))
    return result


def plot_loss_curve(
    train_losses: list[float],
    path: Path,
    val_losses: list[float] | None = None,
    title: str = "Training Loss",
    xlabel: str = "Epoch",
    smooth: int = 5,
) -> None:
    """Save a train/validation loss curve."""

    path.parent.mkdir(parents=True, exist_ok=True)
    xs = list(range(1, len(train_losses) + 1))
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(xs, train_losses, alpha=0.30, color="steelblue", linewidth=1, label="train")
    if smooth > 1 and len(train_losses) >= smooth:
        ax.plot(xs, _moving_avg(train_losses, smooth), color="steelblue", linewidth=2, label=f"train smoothed w={smooth}")
    if val_losses:
        val_xs = list(range(1, len(val_losses) + 1))
        ax.plot(val_xs, val_losses, alpha=0.35, color="crimson", linewidth=1.5, label="val")
        if smooth > 1 and len(val_losses) >= smooth:
            ax.plot(val_xs, _moving_avg(val_losses, smooth), color="crimson", linewidth=2, label=f"val smoothed w={smooth}")
        best_idx = val_losses.index(min(val_losses))
        ax.axvline(x=best_idx + 1, color="crimson", linestyle="--", alpha=0.6)
    ax.legend(fontsize=9)
    ax.set_title(title, fontsize=13)
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel("Loss", fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_fid_curve(fid_scores: list[tuple[int, float]], path: Path) -> None:
    """Save FID over epochs."""

    if not fid_scores:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    epochs, scores = zip(*fid_scores)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(epochs, scores, marker="o", color="crimson", linewidth=2, markersize=6)
    ax.set_title("FID During Training (lower is better)", fontsize=13)
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("FID", fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_is_curve(is_scores: list[tuple[int, float, float]], path: Path) -> None:
    """Save Inception Score over epochs."""

    if not is_scores:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    epochs = [item[0] for item in is_scores]
    means = [item[1] for item in is_scores]
    stds = [item[2] for item in is_scores]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(epochs, means, marker="o", color="darkorange", linewidth=2, markersize=6, label="IS mean")
    ax.fill_between(epochs, [m - s for m, s in zip(means, stds)], [m + s for m, s in zip(means, stds)], alpha=0.20, color="darkorange", label="+/- 1 std")
    ax.set_title("Inception Score During Training (higher is better)", fontsize=13)
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Inception Score", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_psnr_curve(psnr_scores: list[tuple[int, float]], path: Path, val_psnr_scores: list[tuple[int, float]] | None = None) -> None:
    """Save PSNR over epochs."""

    if not psnr_scores and not val_psnr_scores:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    if psnr_scores:
        epochs, values = zip(*psnr_scores)
        ax.plot(epochs, values, marker="o", color="seagreen", linewidth=2, markersize=6, label="train PSNR")
    if val_psnr_scores:
        epochs, values = zip(*val_psnr_scores)
        ax.plot(epochs, values, marker="s", color="darkorange", linewidth=2, markersize=5, label="val PSNR")
    ax.set_title("VAE PSNR (higher is better)", fontsize=13)
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("PSNR (dB)", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_ssim_curve(
    train_ssim_scores: list[tuple[int, float]],
    path: Path,
    val_ssim_scores: list[tuple[int, float]] | None = None,
) -> None:
    """Save SSIM over epochs."""

    if not train_ssim_scores and not val_ssim_scores:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    if train_ssim_scores:
        epochs, values = zip(*train_ssim_scores)
        ax.plot(epochs, values, marker="o", color="seagreen", linewidth=2, markersize=6, label="train SSIM")
    if val_ssim_scores:
        epochs, values = zip(*val_ssim_scores)
        ax.plot(epochs, values, marker="s", color="darkorange", linewidth=2, markersize=5, label="val SSIM")
    ax.set_title("VAE SSIM (higher is better)", fontsize=13)
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("SSIM", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_metrics_json(metrics: Mapping[str, Any], path: Path) -> None:
    """Persist metrics as JSON while converting NaN/Inf to strings."""

    path.parent.mkdir(parents=True, exist_ok=True)

    def clean(obj: Any) -> Any:
        if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
            return str(obj)
        if isinstance(obj, dict):
            return {key: clean(value) for key, value in obj.items()}
        if isinstance(obj, list):
            return [clean(value) for value in obj]
        return obj

    with path.open("w", encoding="utf-8") as handle:
        json.dump(clean(metrics), handle, indent=2)
