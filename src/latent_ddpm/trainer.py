"""Training, sampling, and evaluation for compact VAE latent diffusion."""

from __future__ import annotations

import json
import math
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Any, TypeAlias

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import DataConfig, DiffusionConfig, TrainingConfig, VAEConfig, dataclass_to_dict, ensure_output_dir
from .datasets import build_dataloader, build_train_val_dataloaders
from .diffusion import DDPMScheduler
from .metrics import (
    build_ssim_metric,
    compute_fid,
    compute_flops,
    compute_inception_score,
    count_parameters,
    format_number,
    plot_fid_curve,
    plot_is_curve,
    plot_loss_curve,
    plot_psnr_curve,
    plot_ssim_curve,
    psnr,
    save_metrics_json,
    ssim,
)
from .models import CompactLatentUNet, CompactVAE, Downsample
from .utils import save_checkpoint, save_image_grid, save_json, set_seed

Checkpoint: TypeAlias = dict[str, Any]
LatentStats: TypeAlias = dict[str, Any]
MetricPayload: TypeAlias = dict[str, Any]


def _vae_checkpoint(
    epoch: int,
    model: CompactVAE,
    vae_config: VAEConfig,
    data_config: DataConfig,
    train_config: TrainingConfig,
    **extra,
) -> Checkpoint:
    return {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "vae_config": dataclass_to_dict(vae_config),
        "data_config": dataclass_to_dict(data_config),
        "train_config": dataclass_to_dict(train_config),
        **extra,
    }


def _diffusion_checkpoint(
    epoch: int,
    denoiser: CompactLatentUNet,
    ema_denoiser: nn.Module,
    diffusion_config: DiffusionConfig,
    data_config: DataConfig,
    train_config: TrainingConfig,
    latent_stats: LatentStats,
    **extra,
) -> Checkpoint:
    return {
        "epoch": epoch,
        "model_state": denoiser.state_dict(),
        "ema_model_state": ema_denoiser.state_dict(),
        "diffusion_config": dataclass_to_dict(diffusion_config),
        "data_config": dataclass_to_dict(data_config),
        "train_config": dataclass_to_dict(train_config),
        "latent_stats": latent_stats,
        **extra,
    }


def _image_diffusion_checkpoint(
    epoch: int,
    denoiser: CompactLatentUNet,
    ema_denoiser: nn.Module,
    diffusion_config: DiffusionConfig,
    data_config: DataConfig,
    train_config: TrainingConfig,
    **extra,
) -> Checkpoint:
    return {
        "epoch": epoch,
        "model_state": denoiser.state_dict(),
        "ema_model_state": ema_denoiser.state_dict(),
        "diffusion_config": dataclass_to_dict(diffusion_config),
        "data_config": dataclass_to_dict(data_config),
        "train_config": dataclass_to_dict(train_config),
        "space": "image",
        **extra,
    }


def _latent_downsample_factor(vae: CompactVAE) -> int:
    num_downsamples = sum(1 for module in vae.encoder.modules() if isinstance(module, Downsample))
    return 2 ** num_downsamples


def _kl_per_image(mu: Tensor, logvar: Tensor) -> Tensor:
    return -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp()).flatten(1).mean(dim=1)


def _ssim_loss(recon: Tensor, target: Tensor) -> Tensor:
    """Small differentiable SSIM loss for tensors in [-1, 1]."""

    recon = (recon.float() + 1.0) * 0.5
    target = (target.float() + 1.0) * 0.5
    c1 = 0.01**2
    c2 = 0.03**2
    mu_x = F.avg_pool2d(recon, kernel_size=3, stride=1, padding=1)
    mu_y = F.avg_pool2d(target, kernel_size=3, stride=1, padding=1)
    sigma_x = F.avg_pool2d(recon * recon, kernel_size=3, stride=1, padding=1) - mu_x.pow(2)
    sigma_y = F.avg_pool2d(target * target, kernel_size=3, stride=1, padding=1) - mu_y.pow(2)
    sigma_xy = F.avg_pool2d(recon * target, kernel_size=3, stride=1, padding=1) - mu_x * mu_y
    score = ((2.0 * mu_x * mu_y + c1) * (2.0 * sigma_xy + c2)) / (
        (mu_x.pow(2) + mu_y.pow(2) + c1) * (sigma_x + sigma_y + c2)
    )
    return (1.0 - score.clamp(0.0, 1.0)).mean()


def _vae_loss(
    recon: Tensor,
    images: Tensor,
    mu: Tensor,
    logvar: Tensor,
    vae_config: VAEConfig,
    epoch: int,
) -> tuple[Tensor, dict[str, float]]:
    mse = F.mse_loss(recon, images)
    l1 = F.l1_loss(recon, images)
    ssim_term = _ssim_loss(recon, images)
    kl = _kl_per_image(mu, logvar).mean()
    warmup = min(1.0, epoch / max(vae_config.kl_warmup_epochs, 1))
    kl_weight = vae_config.kl_weight * warmup
    total = mse + vae_config.l1_weight * l1 + vae_config.ssim_weight * ssim_term + kl_weight * kl
    return total, {
        "loss": float(total.detach().item()),
        "mse": float(mse.detach().item()),
        "l1": float(l1.detach().item()),
        "ssim_loss": float(ssim_term.detach().item()),
        "kl": float(kl.detach().item()),
        "kl_weight": float(kl_weight),
    }


@torch.no_grad()
def _eval_vae(model: CompactVAE, loader: DataLoader, device: torch.device, mixed_precision: bool) -> tuple[float, float, float]:
    model.eval()
    total = 0
    mse_sum = 0.0
    ssim_sum = 0.0
    ssim_count = 0
    metric = build_ssim_metric(device)
    for images, _ in loader:
        images = images.to(device)
        with torch.autocast(device_type=device.type, enabled=mixed_precision and device.type == "cuda"):
            recon = model.decode(model.encode(images, sample=False))
        batch = images.shape[0]
        mse_val = F.mse_loss(recon.float(), images.float()).item()
        mse_sum += mse_val * batch
        total += batch
        if metric is not None:
            ssim_sum += ssim(recon.float(), images.float(), metric=metric) * batch
            ssim_count += batch
    avg_mse = mse_sum / max(total, 1)
    avg_psnr = float("inf") if avg_mse == 0.0 else 20.0 * math.log10(2.0) - 10.0 * math.log10(avg_mse)
    avg_ssim = ssim_sum / ssim_count if ssim_count else float("nan")
    return avg_mse, avg_psnr, avg_ssim


def _save_vae_progress(
    output_dir: Path,
    train_losses: list[float],
    val_losses: list[float],
    train_psnr_scores: list[tuple[int, float]],
    val_psnr_scores: list[tuple[int, float]],
    train_ssim_scores: list[tuple[int, float]],
    val_ssim_scores: list[tuple[int, float]],
    best_epoch: int,
    best_val: float,
    test_mse: float | None = None,
    test_psnr: float | None = None,
    test_ssim: float | None = None,
    interrupted: bool = False,
) -> None:
    """Persist VAE metrics/curves during training so interrupted runs remain reportable."""

    plot_loss_curve(train_losses, output_dir / "curves" / "vae_loss.png", val_losses=val_losses, title="VAE Loss / Val MSE")
    plot_psnr_curve(train_psnr_scores, output_dir / "curves" / "vae_psnr.png", val_psnr_scores=val_psnr_scores)
    plot_ssim_curve(train_ssim_scores, output_dir / "curves" / "vae_ssim.png", val_ssim_scores=val_ssim_scores)
    metrics = {
        "epoch_losses": train_losses,
        "val_epoch_losses": val_losses,
        "train_psnr_scores": [{"epoch": e, "psnr_db": p} for e, p in train_psnr_scores],
        "val_psnr_scores": [{"epoch": e, "psnr_db": p} for e, p in val_psnr_scores],
        "train_ssim_scores": [{"epoch": e, "ssim": s} for e, s in train_ssim_scores],
        "val_ssim_scores": [{"epoch": e, "ssim": s} for e, s in val_ssim_scores],
        "best_val_epoch": best_epoch,
        "best_val_loss": best_val if math.isfinite(best_val) else None,
        "interrupted": interrupted,
    }
    if test_mse is not None:
        metrics.update(
            {
                "test_mse": test_mse,
                "test_psnr_db": test_psnr,
                "test_ssim": test_ssim,
            }
        )
    save_metrics_json(metrics, output_dir / "metrics" / "vae_metrics.json")


def _build_ema_model(model: nn.Module) -> nn.Module:
    ema = deepcopy(model)
    ema.eval()
    for parameter in ema.parameters():
        parameter.requires_grad_(False)
    return ema


@torch.no_grad()
def _update_ema_model(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    ema_state = ema_model.state_dict()
    model_state = model.state_dict()
    for name, value in model_state.items():
        target = ema_state[name]
        if torch.is_floating_point(value):
            target.mul_(decay).add_(value.detach(), alpha=1.0 - decay)
        else:
            target.copy_(value)


@torch.no_grad()
def _collect_real_images(loader: DataLoader, num_images: int) -> Tensor:
    batches: list[Tensor] = []
    count = 0
    for images, _ in loader:
        batches.append(images)
        count += images.shape[0]
        if count >= num_images:
            break
    return torch.cat(batches, dim=0)[:num_images]


def _prepare_class_labels(
    labels: Tensor,
    diffusion_config: DiffusionConfig,
    device: torch.device,
    dropout: float = 0.0,
) -> Tensor | None:
    """Return CIFAR labels with optional classifier-free dropout, or None for unconditional runs."""

    if diffusion_config.num_classes <= 0:
        return None
    labels = labels.to(device).long()
    if dropout > 0.0:
        mask = torch.rand(labels.shape, device=device) < dropout
        null_labels = torch.full_like(labels, diffusion_config.num_classes)
        labels = torch.where(mask, null_labels, labels)
    return labels


def _balanced_class_labels(
    start: int,
    count: int,
    diffusion_config: DiffusionConfig,
    device: torch.device,
) -> Tensor | None:
    """Create deterministic class-balanced labels for conditional sampling/evaluation."""

    if diffusion_config.num_classes <= 0:
        return None
    labels = torch.arange(start, start + count, device=device, dtype=torch.long)
    return labels.remainder(diffusion_config.num_classes)


def _predict_noise(
    denoiser: CompactLatentUNet,
    x: Tensor,
    timesteps: Tensor,
    labels: Tensor | None = None,
    guidance_scale: float = 1.0,
) -> Tensor:
    """Predict noise, optionally using classifier-free guidance for class-conditional models."""

    if labels is None or denoiser.config.num_classes <= 0 or guidance_scale == 1.0:
        return denoiser(x, timesteps, labels)
    cond = denoiser(x, timesteps, labels)
    null_labels = torch.full_like(labels, denoiser.config.num_classes)
    uncond = denoiser(x, timesteps, null_labels)
    return uncond + guidance_scale * (cond - uncond)


def train_vae(
    model: CompactVAE,
    data_config: DataConfig,
    train_config: TrainingConfig,
    vae_config: VAEConfig,
    device: torch.device,
) -> Path:
    """Train the compact KL-VAE and save metrics/checkpoints."""

    set_seed(train_config.seed)
    model.to(device)
    output_dir = ensure_output_dir(train_config.output_dir)
    save_json(dataclass_to_dict(vae_config), output_dir / "vae_config.json")
    train_loader, val_loader = build_train_val_dataloaders(data_config, train_config.batch_size, train_config.seed)
    test_loader = build_dataloader(data_config, batch_size=train_config.batch_size, train=False, shuffle=False)

    optimizer = AdamW(model.parameters(), lr=train_config.learning_rate, weight_decay=train_config.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=train_config.mixed_precision and device.type == "cuda")

    params = count_parameters(model, trainable_only=False)
    dummy = torch.zeros(1, 3, data_config.image_size, data_config.image_size, device=device)
    flops = compute_flops(model, dummy)
    print(f"[VAE] {format_number(params)} params | {format_number(flops)} FLOPs/forward")

    train_losses: list[float] = []
    val_losses: list[float] = []
    train_psnr_scores: list[tuple[int, float]] = []
    val_psnr_scores: list[tuple[int, float]] = []
    train_ssim_scores: list[tuple[int, float]] = []
    val_ssim_scores: list[tuple[int, float]] = []
    best_val = math.inf
    best_state: dict[str, Tensor] | None = None
    best_epoch = 0
    patience_counter = 0

    accum = max(train_config.grad_accum_steps, 1)
    for epoch in range(1, train_config.epochs + 1):
        model.train()
        step_metrics: list[dict[str, float]] = []
        last_recon: Tensor | None = None
        last_images: Tensor | None = None
        optimizer.zero_grad(set_to_none=True)
        progress = tqdm(train_loader, desc=f"vae epoch {epoch}/{train_config.epochs}")

        for step, (images, _) in enumerate(progress, start=1):
            images = images.to(device)
            with torch.autocast(device_type=device.type, enabled=train_config.mixed_precision and device.type == "cuda"):
                recon, mu, logvar = model(images)
                loss, metrics = _vae_loss(recon, images, mu, logvar, vae_config, epoch)
                scaled_loss = loss / accum
            scaler.scale(scaled_loss).backward()
            if step % accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), train_config.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            step_metrics.append(metrics)
            last_recon = recon.detach().cpu()
            last_images = images.detach().cpu()
            if step % train_config.log_every == 0:
                progress.set_postfix(loss=f"{metrics['loss']:.4f}", kl=f"{metrics['kl']:.3f}")

        train_loss = sum(item["loss"] for item in step_metrics) / max(len(step_metrics), 1)
        train_losses.append(train_loss)
        val_mse, val_psnr, val_ssim = _eval_vae(model, val_loader, device, train_config.mixed_precision)
        if last_recon is not None and last_images is not None:
            train_psnr = psnr(last_recon[:16], last_images[:16])
            train_ssim = ssim(last_recon[:16], last_images[:16])
        else:
            train_psnr = float("nan")
            train_ssim = float("nan")
        val_losses.append(val_mse)
        train_psnr_scores.append((epoch, train_psnr))
        val_psnr_scores.append((epoch, val_psnr))
        train_ssim_scores.append((epoch, train_ssim))
        val_ssim_scores.append((epoch, val_ssim))
        print(
            f"  epoch {epoch}: train_loss={train_loss:.4f} val_mse={val_mse:.4f} "
            f"val_psnr={val_psnr:.2f} val_ssim={val_ssim:.4f}"
        )

        if val_mse < best_val:
            best_val = val_mse
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
            patience_counter = 0
            save_checkpoint(
                _vae_checkpoint(epoch, model, vae_config, data_config, train_config, val_mse=val_mse),
                output_dir / "best_vae.pt",
            )
        else:
            patience_counter += 1

        should_stop = train_config.patience > 0 and patience_counter >= train_config.patience
        should_save = epoch % train_config.save_every == 0 or epoch == train_config.epochs or should_stop
        if should_save:
            if last_recon is not None:
                save_image_grid(last_recon[:16], output_dir / f"vae_preview_epoch_{epoch:04d}.png")
                if last_images is not None:
                    print(f"  preview PSNR={psnr(last_recon[:16], last_images[:16]):.2f}")
            save_checkpoint(_vae_checkpoint(epoch, model, vae_config, data_config, train_config), output_dir / "vae.pt")
        _save_vae_progress(
            output_dir,
            train_losses,
            val_losses,
            train_psnr_scores,
            val_psnr_scores,
            train_ssim_scores,
            val_ssim_scores,
            best_epoch,
            best_val,
        )
        if should_stop:
            print(f"  Early stopping after {patience_counter} epochs without val improvement.")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    test_mse, test_psnr, test_ssim = _eval_vae(model, test_loader, device, train_config.mixed_precision)
    print(f"[VAE Final] best_epoch={best_epoch} test_mse={test_mse:.4f} test_psnr={test_psnr:.2f} test_ssim={test_ssim:.4f}")

    _save_vae_progress(
        output_dir,
        train_losses,
        val_losses,
        train_psnr_scores,
        val_psnr_scores,
        train_ssim_scores,
        val_ssim_scores,
        best_epoch,
        best_val,
        test_mse=test_mse,
        test_psnr=test_psnr,
        test_ssim=test_ssim,
    )
    save_json(dataclass_to_dict(vae_config), output_dir / "vae_config.json")
    return output_dir / "best_vae.pt"


@torch.no_grad()
def compute_latent_stats(
    vae: CompactVAE,
    data_config: DataConfig,
    train_config: TrainingConfig,
    device: torch.device,
    output_path: str | Path,
) -> LatentStats:
    """Compute per-channel latent mean/std from posterior means."""

    stats_data_config = replace(data_config, random_flip=False)
    train_loader, _ = build_train_val_dataloaders(stats_data_config, train_config.batch_size, train_config.seed)
    vae.to(device).eval()
    sum_channels: Tensor | None = None
    sq_sum_channels: Tensor | None = None
    count = 0
    min_val = math.inf
    max_val = -math.inf
    for images, _ in tqdm(train_loader, desc="latent stats"):
        images = images.to(device)
        latents = vae.encode(images, sample=False).float()
        flat = latents.permute(1, 0, 2, 3).reshape(latents.shape[1], -1)
        batch_sum = flat.sum(dim=1).cpu()
        batch_sq_sum = flat.pow(2).sum(dim=1).cpu()
        sum_channels = batch_sum if sum_channels is None else sum_channels + batch_sum
        sq_sum_channels = batch_sq_sum if sq_sum_channels is None else sq_sum_channels + batch_sq_sum
        count += flat.shape[1]
        min_val = min(min_val, float(latents.min().item()))
        max_val = max(max_val, float(latents.max().item()))

    if sum_channels is None or sq_sum_channels is None:
        raise RuntimeError("Could not compute latent stats from an empty dataloader.")
    mean = sum_channels / count
    var = (sq_sum_channels / count) - mean.pow(2)
    std = var.clamp_min(1e-8).sqrt()
    payload = {
        "dataset_split": "cifar10_train",
        "num_latent_values_per_channel": count,
        "latent_channels": int(mean.numel()),
        "channel_mean": mean.tolist(),
        "channel_std": std.tolist(),
        "overall_mean": float(mean.mean().item()),
        "overall_std": float(std.mean().item()),
        "overall_min": min_val,
        "overall_max": max_val,
        "note": "Computed from VAE posterior means; used to standardize diffusion latents.",
    }
    save_json(payload, Path(output_path))
    print(f"[Latent Stats] saved to {output_path}")
    return payload


def load_latent_stats(path: str | Path, device: torch.device) -> LatentStats:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    mean = torch.tensor(payload["channel_mean"], dtype=torch.float32, device=device).view(1, -1, 1, 1)
    std = torch.tensor(payload["channel_std"], dtype=torch.float32, device=device).view(1, -1, 1, 1).clamp_min(1e-6)
    payload["_mean_tensor"] = mean
    payload["_std_tensor"] = std
    return payload


def _standardize(latents: Tensor, stats: LatentStats) -> Tensor:
    return (latents - stats["_mean_tensor"]) / stats["_std_tensor"]


def _unstandardize(latents: Tensor, stats: LatentStats) -> Tensor:
    return latents * stats["_std_tensor"] + stats["_mean_tensor"]


def _log_model_stats(
    vae: CompactVAE,
    denoiser: CompactLatentUNet,
    data_config: DataConfig,
    diffusion_config: DiffusionConfig,
    output_dir: Path,
    device: torch.device,
) -> None:
    factor = _latent_downsample_factor(vae)
    latent_spatial = max(data_config.image_size // factor, 1)
    dummy_img = torch.zeros(1, 3, data_config.image_size, data_config.image_size, device=device)
    dummy_lat = torch.zeros(1, diffusion_config.latent_channels, latent_spatial, latent_spatial, device=device)
    dummy_t = torch.zeros(1, dtype=torch.long, device=device)
    vae_params = count_parameters(vae, trainable_only=False)
    denoiser_params = count_parameters(denoiser, trainable_only=False)
    stats = {
        "vae_parameters": vae_params,
        "vae_parameters_str": format_number(vae_params),
        "denoiser_parameters": denoiser_params,
        "denoiser_parameters_str": format_number(denoiser_params),
        "total_parameters": vae_params + denoiser_params,
        "total_parameters_str": format_number(vae_params + denoiser_params),
        "vae_flops_per_forward": compute_flops(vae, dummy_img),
        "denoiser_flops_per_forward": compute_flops(denoiser, dummy_lat, dummy_t),
    }
    save_metrics_json(stats, output_dir / "metrics" / "model_stats.json")
    print(f"[Model Stats] VAE={format_number(vae_params)} UNet={format_number(denoiser_params)}")


def _log_image_model_stats(
    denoiser: CompactLatentUNet,
    data_config: DataConfig,
    diffusion_config: DiffusionConfig,
    output_dir: Path,
    device: torch.device,
) -> None:
    dummy_img = torch.zeros(1, diffusion_config.latent_channels, data_config.image_size, data_config.image_size, device=device)
    dummy_t = torch.zeros(1, dtype=torch.long, device=device)
    denoiser_params = count_parameters(denoiser, trainable_only=False)
    stats = {
        "space": "image",
        "denoiser_parameters": denoiser_params,
        "denoiser_parameters_str": format_number(denoiser_params),
        "total_parameters": denoiser_params,
        "total_parameters_str": format_number(denoiser_params),
        "denoiser_flops_per_forward": compute_flops(denoiser, dummy_img, dummy_t),
    }
    save_metrics_json(stats, output_dir / "metrics" / "model_stats.json")
    print(f"[Image Model Stats] UNet={format_number(denoiser_params)}")


def _save_diffusion_progress(
    output_dir: Path,
    train_losses: list[float],
    val_losses: list[float],
    lr_history: list[float],
    fid_scores: list[tuple[int, float]],
    is_scores: list[tuple[int, float, float]],
    best_fid: float,
) -> None:
    """Persist diffusion metrics/curves during training so interrupted runs are still usable."""

    plot_loss_curve(
        train_losses,
        output_dir / "curves" / "diffusion_loss.png",
        val_losses=val_losses,
        title="Diffusion Noise Prediction Loss",
    )
    plot_fid_curve(fid_scores, output_dir / "curves" / "fid_curve.png")
    plot_is_curve(is_scores, output_dir / "curves" / "inception_score_curve.png")
    best_val_epoch = val_losses.index(min(val_losses)) + 1 if val_losses else 0
    save_metrics_json(
        {
            "epoch_losses": train_losses,
            "val_epoch_losses": val_losses,
            "learning_rates": lr_history,
            "fid_scores": [{"epoch": e, "fid": f} for e, f in fid_scores],
            "is_scores": [{"epoch": e, "is_mean": m, "is_std": s} for e, m, s in is_scores],
            "best_fid": best_fid if math.isfinite(best_fid) else None,
            "best_val_epoch": best_val_epoch,
            "best_val_loss": min(val_losses) if val_losses else None,
        },
        output_dir / "metrics" / "diffusion_metrics.json",
    )


def train_diffusion(
    vae: CompactVAE,
    denoiser: CompactLatentUNet,
    data_config: DataConfig,
    train_config: TrainingConfig,
    diffusion_config: DiffusionConfig,
    device: torch.device,
    latent_stats_path: str | Path,
    resume_checkpoint: str | Path | None = None,
) -> Path:
    """Train the latent denoiser on standardized VAE posterior means."""

    set_seed(train_config.seed)
    output_dir = ensure_output_dir(train_config.output_dir)
    latent_stats = load_latent_stats(latent_stats_path, device)
    vae.to(device).eval()
    denoiser.to(device).train()
    for parameter in vae.parameters():
        parameter.requires_grad_(False)

    train_loader, val_loader = build_train_val_dataloaders(data_config, train_config.batch_size, train_config.seed)
    eval_batch_size = min(64, train_config.batch_size)
    fid_loader = build_dataloader(data_config, batch_size=eval_batch_size, train=False, shuffle=False)
    scheduler = DDPMScheduler(diffusion_config).to(device)
    optimizer = AdamW(denoiser.parameters(), lr=train_config.learning_rate, weight_decay=train_config.weight_decay)
    lr_scheduler = CosineAnnealingLR(optimizer, T_max=max(train_config.epochs, 1), eta_min=train_config.min_learning_rate)
    scaler = torch.amp.GradScaler("cuda", enabled=train_config.mixed_precision and device.type == "cuda")
    ema_denoiser = _build_ema_model(denoiser).to(device)
    _log_model_stats(vae, denoiser, data_config, diffusion_config, output_dir, device)
    save_json(dataclass_to_dict(diffusion_config), output_dir / "diffusion_config.json")
    save_json(dataclass_to_dict(train_config), output_dir / "diffusion_train_config.json")

    train_losses: list[float] = []
    val_losses: list[float] = []
    fid_scores: list[tuple[int, float]] = []
    is_scores: list[tuple[int, float, float]] = []
    lr_history: list[float] = []
    best_fid = math.inf
    best_val = math.inf
    start_epoch = 1
    accum = max(train_config.grad_accum_steps, 1)
    clean_latent_stats = {k: v for k, v in latent_stats.items() if not k.startswith("_")}

    if resume_checkpoint:
        state = torch.load(resume_checkpoint, map_location=device, weights_only=True)
        denoiser.load_state_dict(state["model_state"])
        ema_denoiser.load_state_dict(state.get("ema_model_state", state["model_state"]))
        if "optimizer_state" in state:
            optimizer.load_state_dict(state["optimizer_state"])
        if "lr_scheduler_state" in state:
            lr_scheduler.load_state_dict(state["lr_scheduler_state"])
        start_epoch = int(state.get("epoch", 0)) + 1
        print(f"[Diffusion] resumed from {resume_checkpoint} at epoch {start_epoch}")

    (output_dir / "samples").mkdir(parents=True, exist_ok=True)
    for epoch in range(start_epoch, train_config.epochs + 1):
        denoiser.train()
        step_losses: list[float] = []
        optimizer.zero_grad(set_to_none=True)
        progress = tqdm(train_loader, desc=f"diffusion epoch {epoch}/{train_config.epochs}")
        for step, (images, labels) in enumerate(progress, start=1):
            images = images.to(device)
            with torch.no_grad():
                latents = _standardize(vae.encode(images, sample=False), latent_stats)
            noise = torch.randn_like(latents)
            timesteps = torch.randint(0, diffusion_config.timesteps, (latents.shape[0],), device=device)
            noisy = scheduler.add_noise(latents, noise, timesteps)
            class_labels = _prepare_class_labels(labels, diffusion_config, device, diffusion_config.class_dropout)
            with torch.autocast(device_type=device.type, enabled=train_config.mixed_precision and device.type == "cuda"):
                pred = denoiser(noisy, timesteps, class_labels)
                loss = F.mse_loss(pred, noise)
                scaled_loss = loss / accum
            scaler.scale(scaled_loss).backward()
            if step % accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(denoiser.parameters(), train_config.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                _update_ema_model(ema_denoiser, denoiser, train_config.ema_decay)
            step_losses.append(float(loss.detach().item()))
            if step % train_config.log_every == 0:
                progress.set_postfix(loss=f"{loss.item():.4f}")

        epoch_loss = sum(step_losses) / max(len(step_losses), 1)
        current_lr = optimizer.param_groups[0]["lr"]
        train_losses.append(epoch_loss)
        lr_history.append(current_lr)
        lr_scheduler.step()

        val_loss = _eval_diffusion_loss(vae, denoiser, val_loader, scheduler, latent_stats, diffusion_config, train_config, device)
        val_losses.append(val_loss)
        print(f"  epoch {epoch}: train={epoch_loss:.4f} val={val_loss:.4f} lr={current_lr:.6f}")

        if val_loss < best_val:
            best_val = val_loss
            save_checkpoint(
                _diffusion_checkpoint(epoch, denoiser, ema_denoiser, diffusion_config, data_config, train_config, clean_latent_stats, val_loss=val_loss),
                output_dir / "best_diffusion_val.pt",
            )

        do_save = epoch % train_config.save_every == 0 or epoch == train_config.epochs
        do_eval = epoch % train_config.eval_every == 0 or epoch == train_config.epochs
        if do_save:
            save_checkpoint(
                _diffusion_checkpoint(
                    epoch,
                    denoiser,
                    ema_denoiser,
                    diffusion_config,
                    data_config,
                    train_config,
                    clean_latent_stats,
                    optimizer_state=optimizer.state_dict(),
                    lr_scheduler_state=lr_scheduler.state_dict(),
                ),
                output_dir / "diffusion.pt",
            )
            if train_config.keep_epoch_checkpoints:
                save_checkpoint(
                    _diffusion_checkpoint(
                        epoch,
                        denoiser,
                        ema_denoiser,
                        diffusion_config,
                        data_config,
                        train_config,
                        clean_latent_stats,
                        optimizer_state=optimizer.state_dict(),
                        lr_scheduler_state=lr_scheduler.state_dict(),
                    ),
                    output_dir / "checkpoints" / f"diffusion_epoch_{epoch:04d}.pt",
                )
            grid = sample_images(
                vae,
                ema_denoiser,
                diffusion_config,
                latent_stats,
                train_config.sample_grid_n,
                data_config.image_size,
                device,
                method=train_config.sample_method,
                sample_steps=train_config.sample_steps,
                guidance_scale=train_config.guidance_scale,
            )
            save_image_grid(grid, output_dir / "samples" / f"diffusion_epoch_{epoch:04d}.png")

        if do_eval:
            fake = sample_images_batched(
                vae,
                ema_denoiser,
                diffusion_config,
                latent_stats,
                train_config.fid_samples,
                data_config.image_size,
                device,
                method=train_config.sample_method,
                sample_steps=train_config.sample_steps,
                batch_size=eval_batch_size,
                guidance_scale=train_config.guidance_scale,
            ).cpu()
            real = _collect_real_images(fid_loader, train_config.fid_samples)
            fid_val = compute_fid(real, fake, device)
            is_mean, is_std = compute_inception_score(fake, device)
            fid_scores.append((epoch, fid_val))
            is_scores.append((epoch, is_mean, is_std))
            if math.isfinite(fid_val) and fid_val < best_fid:
                best_fid = fid_val
                save_checkpoint(
                    _diffusion_checkpoint(epoch, denoiser, ema_denoiser, diffusion_config, data_config, train_config, clean_latent_stats, best_fid=fid_val),
                    output_dir / "best_diffusion_fid.pt",
                )
            print(f"  [eval] FID={fid_val:.2f} IS={is_mean:.2f}+/-{is_std:.2f}")
            _save_diffusion_progress(output_dir, train_losses, val_losses, lr_history, fid_scores, is_scores, best_fid)

    _save_diffusion_progress(output_dir, train_losses, val_losses, lr_history, fid_scores, is_scores, best_fid)
    save_json(dataclass_to_dict(diffusion_config), output_dir / "diffusion_config.json")
    return output_dir / "diffusion.pt"


def train_image_diffusion(
    denoiser: CompactLatentUNet,
    data_config: DataConfig,
    train_config: TrainingConfig,
    diffusion_config: DiffusionConfig,
    device: torch.device,
    resume_checkpoint: str | Path | None = None,
) -> Path:
    """Train a diffusion model directly on normalized image tensors."""

    set_seed(train_config.seed)
    output_dir = ensure_output_dir(train_config.output_dir)
    denoiser.to(device).train()

    train_loader, val_loader = build_train_val_dataloaders(data_config, train_config.batch_size, train_config.seed)
    eval_batch_size = min(64, train_config.batch_size)
    fid_loader = build_dataloader(data_config, batch_size=eval_batch_size, train=False, shuffle=False)
    scheduler = DDPMScheduler(diffusion_config).to(device)
    optimizer = AdamW(denoiser.parameters(), lr=train_config.learning_rate, weight_decay=train_config.weight_decay)
    lr_scheduler = CosineAnnealingLR(optimizer, T_max=max(train_config.epochs, 1), eta_min=train_config.min_learning_rate)
    scaler = torch.amp.GradScaler("cuda", enabled=train_config.mixed_precision and device.type == "cuda")
    ema_denoiser = _build_ema_model(denoiser).to(device)
    _log_image_model_stats(denoiser, data_config, diffusion_config, output_dir, device)
    save_json(dataclass_to_dict(diffusion_config), output_dir / "diffusion_config.json")
    save_json(dataclass_to_dict(train_config), output_dir / "diffusion_train_config.json")

    train_losses: list[float] = []
    val_losses: list[float] = []
    fid_scores: list[tuple[int, float]] = []
    is_scores: list[tuple[int, float, float]] = []
    lr_history: list[float] = []
    best_fid = math.inf
    best_val = math.inf
    start_epoch = 1
    accum = max(train_config.grad_accum_steps, 1)

    if resume_checkpoint:
        state = torch.load(resume_checkpoint, map_location=device, weights_only=True)
        denoiser.load_state_dict(state["model_state"])
        ema_denoiser.load_state_dict(state.get("ema_model_state", state["model_state"]))
        if "optimizer_state" in state:
            optimizer.load_state_dict(state["optimizer_state"])
        if "lr_scheduler_state" in state:
            lr_scheduler.load_state_dict(state["lr_scheduler_state"])
        start_epoch = int(state.get("epoch", 0)) + 1
        print(f"[Image Diffusion] resumed from {resume_checkpoint} at epoch {start_epoch}")

    (output_dir / "samples").mkdir(parents=True, exist_ok=True)
    for epoch in range(start_epoch, train_config.epochs + 1):
        denoiser.train()
        step_losses: list[float] = []
        optimizer.zero_grad(set_to_none=True)
        progress = tqdm(train_loader, desc=f"image diffusion epoch {epoch}/{train_config.epochs}")
        for step, (images, _) in enumerate(progress, start=1):
            images = images.to(device)
            noise = torch.randn_like(images)
            timesteps = torch.randint(0, diffusion_config.timesteps, (images.shape[0],), device=device)
            noisy = scheduler.add_noise(images, noise, timesteps)
            with torch.autocast(device_type=device.type, enabled=train_config.mixed_precision and device.type == "cuda"):
                pred = denoiser(noisy, timesteps)
                loss = F.mse_loss(pred, noise)
                scaled_loss = loss / accum
            scaler.scale(scaled_loss).backward()
            if step % accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(denoiser.parameters(), train_config.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                _update_ema_model(ema_denoiser, denoiser, train_config.ema_decay)
            step_losses.append(float(loss.detach().item()))
            if step % train_config.log_every == 0:
                progress.set_postfix(loss=f"{loss.item():.4f}")

        epoch_loss = sum(step_losses) / max(len(step_losses), 1)
        current_lr = optimizer.param_groups[0]["lr"]
        train_losses.append(epoch_loss)
        lr_history.append(current_lr)
        lr_scheduler.step()

        val_loss = _eval_image_diffusion_loss(denoiser, val_loader, scheduler, diffusion_config, train_config, device)
        val_losses.append(val_loss)
        print(f"  epoch {epoch}: train={epoch_loss:.4f} val={val_loss:.4f} lr={current_lr:.6f}")

        if val_loss < best_val:
            best_val = val_loss
            save_checkpoint(
                _image_diffusion_checkpoint(epoch, denoiser, ema_denoiser, diffusion_config, data_config, train_config, val_loss=val_loss),
                output_dir / "best_diffusion_val.pt",
            )

        do_save = epoch % train_config.save_every == 0 or epoch == train_config.epochs
        do_eval = epoch % train_config.eval_every == 0 or epoch == train_config.epochs
        if do_save:
            save_checkpoint(
                _image_diffusion_checkpoint(
                    epoch,
                    denoiser,
                    ema_denoiser,
                    diffusion_config,
                    data_config,
                    train_config,
                    optimizer_state=optimizer.state_dict(),
                    lr_scheduler_state=lr_scheduler.state_dict(),
                ),
                output_dir / "diffusion.pt",
            )
            if train_config.keep_epoch_checkpoints:
                save_checkpoint(
                    _image_diffusion_checkpoint(epoch, denoiser, ema_denoiser, diffusion_config, data_config, train_config),
                    output_dir / "checkpoints" / f"diffusion_epoch_{epoch:04d}.pt",
                )
            grid = sample_image_space(
                ema_denoiser,
                diffusion_config,
                train_config.sample_grid_n,
                data_config.image_size,
                device,
                method=train_config.sample_method,
                sample_steps=train_config.sample_steps,
            )
            save_image_grid(grid, output_dir / "samples" / f"diffusion_epoch_{epoch:04d}.png")

        if do_eval:
            fake = sample_image_space_batched(
                ema_denoiser,
                diffusion_config,
                train_config.fid_samples,
                data_config.image_size,
                device,
                method=train_config.sample_method,
                sample_steps=train_config.sample_steps,
                batch_size=eval_batch_size,
            ).cpu()
            real = _collect_real_images(fid_loader, train_config.fid_samples)
            fid_val = compute_fid(real, fake, device)
            is_mean, is_std = compute_inception_score(fake, device)
            fid_scores.append((epoch, fid_val))
            is_scores.append((epoch, is_mean, is_std))
            if math.isfinite(fid_val) and fid_val < best_fid:
                best_fid = fid_val
                save_checkpoint(
                    _image_diffusion_checkpoint(epoch, denoiser, ema_denoiser, diffusion_config, data_config, train_config, best_fid=fid_val),
                    output_dir / "best_diffusion_fid.pt",
                )
            print(f"  [eval] FID={fid_val:.2f} IS={is_mean:.2f}+/-{is_std:.2f}")
            _save_diffusion_progress(output_dir, train_losses, val_losses, lr_history, fid_scores, is_scores, best_fid)

    _save_diffusion_progress(output_dir, train_losses, val_losses, lr_history, fid_scores, is_scores, best_fid)
    save_json(dataclass_to_dict(diffusion_config), output_dir / "diffusion_config.json")
    return output_dir / "diffusion.pt"


@torch.no_grad()
def _eval_diffusion_loss(
    vae: CompactVAE,
    denoiser: CompactLatentUNet,
    loader: DataLoader,
    scheduler: DDPMScheduler,
    latent_stats: LatentStats,
    diffusion_config: DiffusionConfig,
    train_config: TrainingConfig,
    device: torch.device,
) -> float:
    denoiser.eval()
    total_loss = 0.0
    total = 0
    for images, labels in loader:
        images = images.to(device)
        latents = _standardize(vae.encode(images, sample=False), latent_stats)
        noise = torch.randn_like(latents)
        timesteps = torch.randint(0, diffusion_config.timesteps, (latents.shape[0],), device=device)
        noisy = scheduler.add_noise(latents, noise, timesteps)
        class_labels = _prepare_class_labels(labels, diffusion_config, device)
        with torch.autocast(device_type=device.type, enabled=train_config.mixed_precision and device.type == "cuda"):
            pred = denoiser(noisy, timesteps, class_labels)
        batch = images.shape[0]
        total_loss += F.mse_loss(pred.float(), noise.float()).item() * batch
        total += batch
    return total_loss / max(total, 1)


@torch.no_grad()
def _eval_image_diffusion_loss(
    denoiser: CompactLatentUNet,
    loader: DataLoader,
    scheduler: DDPMScheduler,
    diffusion_config: DiffusionConfig,
    train_config: TrainingConfig,
    device: torch.device,
) -> float:
    denoiser.eval()
    total_loss = 0.0
    total = 0
    for images, _ in loader:
        images = images.to(device)
        noise = torch.randn_like(images)
        timesteps = torch.randint(0, diffusion_config.timesteps, (images.shape[0],), device=device)
        noisy = scheduler.add_noise(images, noise, timesteps)
        with torch.autocast(device_type=device.type, enabled=train_config.mixed_precision and device.type == "cuda"):
            pred = denoiser(noisy, timesteps)
        batch = images.shape[0]
        total_loss += F.mse_loss(pred.float(), noise.float()).item() * batch
        total += batch
    return total_loss / max(total, 1)


@torch.no_grad()
def sample_latents(
    denoiser: CompactLatentUNet,
    scheduler: DDPMScheduler,
    shape: tuple[int, int, int, int],
    device: torch.device,
    method: str = "ddim",
    sample_steps: int = 100,
    eta: float = 0.0,
    labels: Tensor | None = None,
    guidance_scale: float = 1.0,
) -> Tensor:
    """Sample standardized latents with DDIM or ancestral DDPM."""

    denoiser.eval()
    latents = torch.randn(shape, device=device)
    if method == "ddpm":
        timesteps = list(range(scheduler.config.timesteps - 1, -1, -1))
        for timestep in tqdm(timesteps, desc="ddpm sampling"):
            t = torch.full((shape[0],), timestep, device=device, dtype=torch.long)
            pred = _predict_noise(denoiser, latents, t, labels, guidance_scale)
            latents = scheduler.step(pred, timestep, latents)
        return latents
    if method != "ddim":
        raise ValueError(f"Unsupported sample method: {method}")

    count = min(sample_steps, scheduler.config.timesteps)
    step_tensor = torch.linspace(scheduler.config.timesteps - 1, 0, count, device=device).round().long()
    timesteps = step_tensor.unique_consecutive().tolist()
    for idx, timestep in enumerate(tqdm(timesteps, desc=f"ddim-{len(timesteps)} sampling")):
        prev_timestep = timesteps[idx + 1] if idx + 1 < len(timesteps) else -1
        t = torch.full((shape[0],), int(timestep), device=device, dtype=torch.long)
        pred = _predict_noise(denoiser, latents, t, labels, guidance_scale)
        latents = scheduler.ddim_step(pred, int(timestep), int(prev_timestep), latents, eta=eta)
    return latents


@torch.no_grad()
def sample_images(
    vae: CompactVAE,
    denoiser: CompactLatentUNet,
    diffusion_config: DiffusionConfig,
    latent_stats: LatentStats,
    num_samples: int,
    image_size: int,
    device: torch.device,
    method: str = "ddim",
    sample_steps: int = 100,
    labels: Tensor | None = None,
    guidance_scale: float = 1.0,
) -> Tensor:
    """Generate decoded images from the latent diffusion model."""

    scheduler = DDPMScheduler(diffusion_config).to(device)
    vae.to(device).eval()
    factor = _latent_downsample_factor(vae)
    latent_spatial = max(image_size // factor, 1)
    if labels is None:
        labels = _balanced_class_labels(0, num_samples, diffusion_config, device)
    elif labels is not None:
        labels = labels.to(device).long()
    latents = sample_latents(
        denoiser.to(device),
        scheduler,
        (num_samples, diffusion_config.latent_channels, latent_spatial, latent_spatial),
        device,
        method=method,
        sample_steps=sample_steps,
        labels=labels,
        guidance_scale=guidance_scale,
    )
    return vae.decode(_unstandardize(latents, latent_stats)).cpu()


@torch.no_grad()
def sample_image_space(
    denoiser: CompactLatentUNet,
    diffusion_config: DiffusionConfig,
    num_samples: int,
    image_size: int,
    device: torch.device,
    method: str = "ddim",
    sample_steps: int = 100,
    labels: Tensor | None = None,
    guidance_scale: float = 1.0,
) -> Tensor:
    """Generate image samples directly from the image-space diffusion model."""

    scheduler = DDPMScheduler(diffusion_config).to(device)
    if labels is None:
        labels = _balanced_class_labels(0, num_samples, diffusion_config, device)
    elif labels is not None:
        labels = labels.to(device).long()
    images = sample_latents(
        denoiser.to(device),
        scheduler,
        (num_samples, diffusion_config.latent_channels, image_size, image_size),
        device,
        method=method,
        sample_steps=sample_steps,
        labels=labels,
        guidance_scale=guidance_scale,
    )
    return images.clamp(-1.0, 1.0).cpu()


@torch.no_grad()
def sample_images_batched(
    vae: CompactVAE,
    denoiser: CompactLatentUNet,
    diffusion_config: DiffusionConfig,
    latent_stats: LatentStats,
    num_samples: int,
    image_size: int,
    device: torch.device,
    method: str = "ddim",
    sample_steps: int = 100,
    batch_size: int = 64,
    guidance_scale: float = 1.0,
) -> Tensor:
    """Generate images in smaller batches to keep evaluation VRAM stable."""

    batches: list[Tensor] = []
    remaining = num_samples
    generated = 0
    while remaining > 0:
        current = min(batch_size, remaining)
        labels = _balanced_class_labels(generated, current, diffusion_config, device)
        batches.append(
            sample_images(
                vae,
                denoiser,
                diffusion_config,
                latent_stats,
                current,
                image_size,
                device,
                method=method,
                sample_steps=sample_steps,
                labels=labels,
                guidance_scale=guidance_scale,
            ).cpu()
        )
        remaining -= current
        generated += current
    return torch.cat(batches, dim=0)


@torch.no_grad()
def sample_image_space_batched(
    denoiser: CompactLatentUNet,
    diffusion_config: DiffusionConfig,
    num_samples: int,
    image_size: int,
    device: torch.device,
    method: str = "ddim",
    sample_steps: int = 100,
    batch_size: int = 64,
    guidance_scale: float = 1.0,
) -> Tensor:
    """Generate image-space diffusion samples in small batches."""

    batches: list[Tensor] = []
    remaining = num_samples
    generated = 0
    while remaining > 0:
        current = min(batch_size, remaining)
        labels = _balanced_class_labels(generated, current, diffusion_config, device)
        batches.append(
            sample_image_space(
                denoiser,
                diffusion_config,
                current,
                image_size,
                device,
                method=method,
                sample_steps=sample_steps,
                labels=labels,
                guidance_scale=guidance_scale,
            ).cpu()
        )
        remaining -= current
        generated += current
    return torch.cat(batches, dim=0)


def evaluate_diffusion(
    vae: CompactVAE,
    denoiser: CompactLatentUNet,
    diffusion_config: DiffusionConfig,
    data_config: DataConfig,
    device: torch.device,
    latent_stats_path: str | Path,
    output_dir: str | Path,
    num_samples: int = 5000,
    method: str = "ddim",
    sample_steps: int = 250,
    guidance_scale: float = 1.0,
) -> MetricPayload:
    """Compute final FID/IS and save a final sample grid."""

    output_path = ensure_output_dir(str(output_dir))
    latent_stats = load_latent_stats(latent_stats_path, device)
    fake = sample_images_batched(
        vae,
        denoiser,
        diffusion_config,
        latent_stats,
        num_samples,
        data_config.image_size,
        device,
        method=method,
        sample_steps=sample_steps,
        batch_size=64,
        guidance_scale=guidance_scale,
    ).cpu()
    real_loader = build_dataloader(data_config, batch_size=64, train=False, shuffle=False)
    real = _collect_real_images(real_loader, num_samples)
    fid_val = compute_fid(real, fake, device)
    is_mean, is_std = compute_inception_score(fake, device)
    save_image_grid(fake[:16], output_path / "samples_final_eval.png")
    metrics = {
        "num_samples": num_samples,
        "sample_method": method,
        "sample_steps": sample_steps,
        "guidance_scale": guidance_scale,
        "fid": fid_val,
        "inception_score_mean": is_mean,
        "inception_score_std": is_std,
    }
    save_metrics_json(metrics, output_path / "metrics" / "final_eval_metrics.json")
    print(f"[Final Eval] FID={fid_val:.2f} IS={is_mean:.2f}+/-{is_std:.2f}")
    return metrics


def evaluate_image_diffusion(
    denoiser: CompactLatentUNet,
    diffusion_config: DiffusionConfig,
    data_config: DataConfig,
    device: torch.device,
    output_dir: str | Path,
    num_samples: int = 5000,
    method: str = "ddim",
    sample_steps: int = 250,
    guidance_scale: float = 1.0,
) -> MetricPayload:
    """Compute final FID/IS for image-space diffusion and save a final grid."""

    output_path = ensure_output_dir(str(output_dir))
    fake = sample_image_space_batched(
        denoiser,
        diffusion_config,
        num_samples,
        data_config.image_size,
        device,
        method=method,
        sample_steps=sample_steps,
        batch_size=32,
        guidance_scale=guidance_scale,
    ).cpu()
    real_loader = build_dataloader(data_config, batch_size=32, train=False, shuffle=False)
    real = _collect_real_images(real_loader, num_samples)
    fid_val = compute_fid(real, fake, device)
    is_mean, is_std = compute_inception_score(fake, device)
    save_image_grid(fake[:16], output_path / "samples_final_eval.png")
    metrics = {
        "space": "image",
        "num_samples": num_samples,
        "sample_method": method,
        "sample_steps": sample_steps,
        "guidance_scale": guidance_scale,
        "fid": fid_val,
        "inception_score_mean": is_mean,
        "inception_score_std": is_std,
    }
    save_metrics_json(metrics, output_path / "metrics" / "final_eval_metrics.json")
    print(f"[Image Final Eval] FID={fid_val:.2f} IS={is_mean:.2f}+/-{is_std:.2f}")
    return metrics
