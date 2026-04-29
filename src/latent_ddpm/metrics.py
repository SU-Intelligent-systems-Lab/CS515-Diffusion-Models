"""Evaluation metrics and visualisation for the latent DDPM pipeline.

Metrics tracked (as per DDPM / LDM literature):
  - MSE loss curve           : Ho et al. 2020 (DDPM)
  - FID                      : Heusel et al. 2017; primary quality metric in DDPM / LDM papers
  - Inception Score (IS)     : Salimans et al. 2016; secondary quality / diversity metric
  - PSNR / SSIM              : standard autoencoder reconstruction metrics
  - FLOPs + parameter count  : model complexity
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

import matplotlib
matplotlib.use("Agg")          # non-interactive backend — safe for training scripts
import matplotlib.pyplot as plt

try:
    from torchmetrics.image.fid import FrechetInceptionDistance
    from torchmetrics.image.inception import InceptionScore
    from torchmetrics.image import StructuralSimilarityIndexMeasure
    _HAS_TORCHMETRICS = True
except ImportError:
    _HAS_TORCHMETRICS = False


# ─── Model statistics ────────────────────────────────────────────────────────

def count_parameters(model: nn.Module) -> int:
    """Return the number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def compute_flops(model: nn.Module, *example_inputs: Tensor) -> int | None:
    """Estimate forward-pass FLOPs via torch.utils.flop_counter (PyTorch >= 2.1).

    Returns None when unavailable rather than raising.
    """
    try:
        from torch.utils.flop_counter import FlopCounterMode
    except ImportError:
        return None

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            fc = FlopCounterMode(display=False)
            with fc:
                model(*example_inputs)
        return fc.get_total_flops()
    finally:
        model.train(was_training)


def format_number(n: int | None) -> str:
    """Human-readable magnitude: 1_234_567 → '1.23 M'."""
    if n is None:
        return "N/A"
    if n >= 1_000_000_000:
        return f"{n / 1e9:.2f} G"
    if n >= 1_000_000:
        return f"{n / 1e6:.2f} M"
    if n >= 1_000:
        return f"{n / 1e3:.2f} K"
    return str(n)


# ─── Per-batch image quality (autoencoder) ───────────────────────────────────

def psnr(recon: Tensor, target: Tensor, max_val: float = 2.0) -> float:
    """PSNR in dB for tensors in [-1, 1].

    max_val = 2.0 because the signal range is 1 − (−1) = 2.
    """
    mse = F.mse_loss(recon.detach().float(), target.detach().float()).item()
    if mse == 0.0:
        return float("inf")
    return 20.0 * math.log10(max_val) - 10.0 * math.log10(mse)


def build_ssim_metric(device: torch.device | None = None) -> nn.Module | None:
    """Create an SSIM metric for tensors in [-1, 1], or None without torchmetrics."""
    if not _HAS_TORCHMETRICS:
        return None
    metric = StructuralSimilarityIndexMeasure(data_range=2.0)
    return metric.to(device) if device is not None else metric


def ssim(recon: Tensor, target: Tensor, metric: nn.Module | None = None) -> float:
    """SSIM for tensors in [-1, 1] (data_range=2). Returns NaN without torchmetrics."""
    if not _HAS_TORCHMETRICS:
        return float("nan")
    metric = metric if metric is not None else StructuralSimilarityIndexMeasure(data_range=2.0)
    return metric(recon.detach().float(), target.detach().float()).item()


# ─── Distribution-level metrics (FID / IS) ───────────────────────────────────

def _to_uint8_inception(images: Tensor, size: int = 299) -> Tensor:
    """Convert [-1, 1] float NCHW to uint8 NCHW at InceptionV3 resolution.

    Processes in float first to avoid precision loss, resizes with bilinear
    interpolation (standard practice for FID on sub-299 px datasets).
    """
    images = (images.clamp(-1.0, 1.0) + 1.0) / 2.0          # → [0, 1] float
    if images.shape[-2] != size or images.shape[-1] != size:
        images = F.interpolate(
            images, size=(size, size), mode="bilinear", align_corners=False
        )
    images = (images * 255.0).clamp(0, 255).to(torch.uint8)
    if images.shape[1] == 1:                                  # grayscale → RGB
        images = images.repeat(1, 3, 1, 1)
    return images


def compute_fid(
    real_images: Tensor,           # [-1, 1] float NCHW on CPU
    fake_images: Tensor,           # [-1, 1] float NCHW on CPU
    device: torch.device,
    inception_batch: int = 64,
) -> float:
    """Fréchet Inception Distance (↓ better).

    Uses InceptionV3 feature layer 2048 as per Heusel et al. 2017.
    Images are converted + resized per batch to avoid large RAM spikes.
    Returns NaN when torchmetrics is not installed.
    """
    if not _HAS_TORCHMETRICS:
        return float("nan")
    metric = FrechetInceptionDistance(feature=2048, reset_real_features=True).to(device)
    for i in range(0, len(real_images), inception_batch):
        b = _to_uint8_inception(real_images[i : i + inception_batch]).to(device)
        metric.update(b, real=True)
    for i in range(0, len(fake_images), inception_batch):
        b = _to_uint8_inception(fake_images[i : i + inception_batch]).to(device)
        metric.update(b, real=False)
    return metric.compute().item()


def compute_inception_score(
    fake_images: Tensor,           # [-1, 1] float NCHW on CPU
    device: torch.device,
    inception_batch: int = 64,
) -> tuple[float, float]:
    """Inception Score — (mean ↑, std).

    Uses unbiased logit features as recommended by Barratt & Sharma 2018.
    Returns (NaN, NaN) when torchmetrics is not installed.
    """
    if not _HAS_TORCHMETRICS:
        return float("nan"), float("nan")
    metric = InceptionScore(feature="logits_unbiased").to(device)
    for i in range(0, len(fake_images), inception_batch):
        b = _to_uint8_inception(fake_images[i : i + inception_batch]).to(device)
        metric.update(b)
    mean, std = metric.compute()
    return mean.item(), std.item()


# ─── Plotting helpers ─────────────────────────────────────────────────────────

def _moving_avg(values: list[float], w: int) -> list[float]:
    result = []
    for i in range(len(values)):
        lo = max(0, i - w // 2)
        hi = min(len(values), lo + w)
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
    """Save an MSE loss-over-epochs curve with optional val series on the same axes.

    When val_losses is provided, a dashed vertical line marks the best val epoch.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    xs = list(range(1, len(train_losses) + 1))
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(xs, train_losses, alpha=0.30, color="steelblue", linewidth=1, label="train per-epoch")
    if smooth > 1 and len(train_losses) >= smooth:
        ax.plot(xs, _moving_avg(train_losses, smooth), color="steelblue", linewidth=2,
                label=f"train smoothed (w={smooth})")
    if val_losses:
        val_xs = list(range(1, len(val_losses) + 1))
        ax.plot(val_xs, val_losses, alpha=0.35, color="crimson", linewidth=1.5, label="val per-epoch")
        if smooth > 1 and len(val_losses) >= smooth:
            ax.plot(val_xs, _moving_avg(val_losses, smooth), color="crimson", linewidth=2,
                    label=f"val smoothed (w={smooth})")
        best_idx   = val_losses.index(min(val_losses))
        best_epoch = best_idx + 1
        ax.axvline(x=best_epoch, color="crimson", linestyle="--", alpha=0.6)
        ax.annotate(
            f"best val\nepoch {best_epoch}",
            xy=(best_epoch, val_losses[best_idx]),
            xytext=(best_epoch + max(1, len(val_losses) * 0.03), val_losses[best_idx]),
            fontsize=8, color="crimson",
            arrowprops=dict(arrowstyle="->", color="crimson", lw=0.8),
        )
    ax.legend(fontsize=9)
    ax.set_title(title, fontsize=13)
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel("MSE Loss", fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_fid_curve(fid_scores: list[tuple[int, float]], path: Path) -> None:
    """Save an FID-over-epochs line plot."""
    if not fid_scores:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    epochs, scores = zip(*fid_scores)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(epochs, scores, marker="o", color="crimson", linewidth=2, markersize=6)
    ax.set_title("FID During Training  (↓ better)", fontsize=13)
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("FID", fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_is_curve(is_scores: list[tuple[int, float, float]], path: Path) -> None:
    """Save an Inception Score-over-epochs plot with ±1 std shading."""
    if not is_scores:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    epochs = [t[0] for t in is_scores]
    means  = [t[1] for t in is_scores]
    stds   = [t[2] for t in is_scores]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(epochs, means, marker="o", color="darkorange", linewidth=2,
            markersize=6, label="IS mean")
    ax.fill_between(
        epochs,
        [m - s for m, s in zip(means, stds)],
        [m + s for m, s in zip(means, stds)],
        alpha=0.20, color="darkorange", label="±1 std",
    )
    ax.set_title("Inception Score During Training  (↑ better)", fontsize=13)
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Inception Score", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_psnr_curve(
    psnr_scores: list[tuple[int, float]],
    path: Path,
    val_psnr_scores: list[tuple[int, float]] | None = None,
) -> None:
    """Save a PSNR-over-epochs plot for the autoencoder.

    Optionally overlays val PSNR (computed on the full val set each epoch).
    """
    if not psnr_scores and not val_psnr_scores:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    if psnr_scores:
        epochs, values = zip(*psnr_scores)
        ax.plot(epochs, values, marker="o", color="seagreen", linewidth=2,
                markersize=6, label="train PSNR")
    if val_psnr_scores:
        val_epochs, val_values = zip(*val_psnr_scores)
        ax.plot(val_epochs, val_values, marker="s", color="darkorange", linewidth=2,
                markersize=5, label="val PSNR")
    ax.set_title("Autoencoder PSNR  (↑ better)", fontsize=13)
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
    """Save an SSIM-over-epochs plot for the autoencoder."""
    if not train_ssim_scores and not val_ssim_scores:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    if train_ssim_scores:
        epochs, values = zip(*train_ssim_scores)
        ax.plot(epochs, values, marker="o", color="seagreen", linewidth=2,
                markersize=6, label="train SSIM")
    if val_ssim_scores:
        val_epochs, val_values = zip(*val_ssim_scores)
        ax.plot(val_epochs, val_values, marker="s", color="darkorange", linewidth=2,
                markersize=5, label="val SSIM")
        finite_vals = [v for v in val_values if math.isfinite(v)]
        if finite_vals:
            best_idx = list(val_values).index(max(finite_vals))
            best_epoch = val_epochs[best_idx]
            ax.axvline(x=best_epoch, color="darkorange", linestyle="--", alpha=0.6)
    ax.set_title("Autoencoder SSIM  (higher is better)", fontsize=13)
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("SSIM", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ─── JSON persistence ─────────────────────────────────────────────────────────

def save_metrics_json(metrics: dict, path: Path) -> None:
    """Persist a metrics dict as JSON; handles NaN / Inf gracefully."""
    path.parent.mkdir(parents=True, exist_ok=True)

    def _clean(obj):
        if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
            return str(obj)
        if isinstance(obj, dict):
            return {k: _clean(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_clean(v) for v in obj]
        return obj

    with open(path, "w") as f:
        json.dump(_clean(metrics), f, indent=2)
