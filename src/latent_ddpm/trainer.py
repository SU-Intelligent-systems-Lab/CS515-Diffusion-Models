"""Training and sampling routines for the compact latent DDPM pipeline."""

from __future__ import annotations

import json
import math
from copy import deepcopy
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import AutoencoderConfig, DataConfig, DiffusionConfig, TrainingConfig, dataclass_to_dict, ensure_output_dir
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
from .models import CompactAutoencoder, CompactLatentUNet, Downsample
from .utils import save_checkpoint, save_image_grid, save_json, set_seed

# ── evaluation cadence ────────────────────────────────────────────────────────
_FID_EVERY       = 20    # compute FID + IS every N diffusion epochs
_NUM_FID_SAMPLES = 1024  # generated + real images per FID evaluation
_SAMPLE_GRID_N   = 16    # images in the periodic sample grid


# ── checkpoint payload builders ───────────────────────────────────────────────

def _make_ae_checkpoint(
    epoch: int,
    model: CompactAutoencoder,
    ae_config: AutoencoderConfig,
    data_config: DataConfig,
    train_config: TrainingConfig,
    **extra,
) -> dict:
    """Build the payload dict saved for autoencoder checkpoints."""
    return {
        "epoch":              epoch,
        "model_state":        model.state_dict(),
        "autoencoder_config": dataclass_to_dict(ae_config),
        "data_config":        dataclass_to_dict(data_config),
        "train_config":       dataclass_to_dict(train_config),
        **extra,
    }


def _make_diff_checkpoint(
    epoch: int,
    denoiser: CompactLatentUNet,
    ema_denoiser: nn.Module,
    diff_config: DiffusionConfig,
    data_config: DataConfig,
    train_config: TrainingConfig,
    **extra,
) -> dict:
    """Build the payload dict saved for diffusion denoiser checkpoints."""
    return {
        "epoch":            epoch,
        "model_state":      denoiser.state_dict(),
        "ema_model_state":  ema_denoiser.state_dict(),
        "diffusion_config": dataclass_to_dict(diff_config),
        "data_config":      dataclass_to_dict(data_config),
        "train_config":     dataclass_to_dict(train_config),
        **extra,
    }


@torch.no_grad()
def _collect_real_images(loader: DataLoader, num_images: int) -> torch.Tensor:
    """Collect up to num_images real images from loader for FID evaluation."""
    batches: list[torch.Tensor] = []
    collected = 0
    for batch, _ in loader:
        batches.append(batch)
        collected += batch.shape[0]
        if collected >= num_images:
            break
    return torch.cat(batches, dim=0)[:num_images]


def _build_ema_model(model: nn.Module) -> nn.Module:
    """Create a non-trainable EMA copy used for sampling and evaluation."""

    ema_model = deepcopy(model)
    ema_model.eval()
    for parameter in ema_model.parameters():
        parameter.requires_grad_(False)
    return ema_model


@torch.no_grad()
def _update_ema_model(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    """Update EMA weights in-place after each optimizer step."""

    ema_state = ema_model.state_dict()
    model_state = model.state_dict()
    for name, value in model_state.items():
        ema_value = ema_state[name]
        if torch.is_floating_point(value):
            ema_value.mul_(decay).add_(value.detach(), alpha=1.0 - decay)
        else:
            ema_value.copy_(value)


# ── model statistics helper ───────────────────────────────────────────────────

def log_model_stats(
    autoencoder: CompactAutoencoder,
    denoiser: CompactLatentUNet,
    image_size: int,
    latent_spatial: int,
    latent_channels: int,
    output_dir: Path,
    device: torch.device,
) -> None:
    """Print and persist parameter counts + FLOPs for both models."""
    ae_params = sum(parameter.numel() for parameter in autoencoder.parameters())
    dn_params = sum(parameter.numel() for parameter in denoiser.parameters())

    dummy_img = torch.zeros(1, 3, image_size, image_size, device=device)
    dummy_lat = torch.zeros(1, latent_channels, latent_spatial, latent_spatial, device=device)
    dummy_t   = torch.zeros(1, dtype=torch.long, device=device)

    ae_flops = compute_flops(autoencoder.to(device), dummy_img)
    dn_flops = compute_flops(denoiser.to(device),    dummy_lat, dummy_t)

    stats: dict = {
        "autoencoder_parameters":        ae_params,
        "autoencoder_parameters_str":    format_number(ae_params),
        "autoencoder_flops_per_forward": ae_flops,
        "autoencoder_flops_str":         format_number(ae_flops),
        "denoiser_parameters":           dn_params,
        "denoiser_parameters_str":       format_number(dn_params),
        "denoiser_flops_per_forward":    dn_flops,
        "denoiser_flops_str":            format_number(dn_flops),
        "total_parameters":              ae_params + dn_params,
        "total_parameters_str":          format_number(ae_params + dn_params),
    }
    save_metrics_json(stats, output_dir / "metrics" / "model_stats.json")

    print("[Model Stats]")
    print(f"  Autoencoder  : {format_number(ae_params):>10} params  |  {format_number(ae_flops):>10} FLOPs/forward")
    print(f"  UNet denoiser: {format_number(dn_params):>10} params  |  {format_number(dn_flops):>10} FLOPs/forward")
    print(f"  Total        : {format_number(ae_params + dn_params):>10} params")


# ── reconstruction eval helper ────────────────────────────────────────────────

@torch.no_grad()
def _eval_reconstruction_on_loader(
    model: CompactAutoencoder,
    loader,
    device: torch.device,
    mixed_precision: bool,
) -> tuple[float, float, float]:
    """Return (avg MSE, PSNR in dB, avg SSIM) over all images in loader."""
    model.eval()
    total_images = 0
    mse_sum = 0.0
    ssim_sum = 0.0
    ssim_count = 0
    ssim_metric = build_ssim_metric(device)
    for imgs, _ in loader:
        imgs = imgs.to(device)
        with torch.autocast(device_type=device.type, enabled=mixed_precision and device.type == "cuda"):
            recon = model(imgs)
        batch_size = imgs.shape[0]
        batch_mse = F.mse_loss(recon.float(), imgs.float()).item()
        mse_sum += batch_mse * batch_size
        total_images += batch_size
        if ssim_metric is not None:
            ssim_sum += ssim(recon.float(), imgs.float(), metric=ssim_metric) * batch_size
            ssim_count += batch_size

    avg_mse = mse_sum / max(total_images, 1)
    avg_psnr = float("inf") if avg_mse == 0.0 else 20.0 * math.log10(2.0) - 10.0 * math.log10(avg_mse)
    avg_ssim = ssim_sum / ssim_count if ssim_count else float("nan")
    return avg_mse, avg_psnr, avg_ssim


# ── autoencoder training ──────────────────────────────────────────────────────

def train_autoencoder(
    model: CompactAutoencoder,
    data_config: DataConfig,
    train_config: TrainingConfig,
    autoencoder_config: AutoencoderConfig,
    device: torch.device,
) -> Path:
    """Train the autoencoder using reconstruction loss.

    Tracked metrics (saved to outputs/metrics/autoencoder_metrics.json):
      - per-epoch MSE train and val loss
      - PSNR (dB) and SSIM over train and val sets every epoch
      - test MSE, PSNR, and SSIM for the best-val-MSE checkpoint

    Saved artefacts:
      - outputs/best_autoencoder.pt          (best val MSE checkpoint)
      - outputs/best_autoencoder_ssim.pt     (best val SSIM checkpoint)
      - outputs/autoencoder.pt               (periodic checkpoint)
      - outputs/curves/autoencoder_loss.png  (train + val on same axes)
      - outputs/curves/autoencoder_psnr.png  (train + val PSNR)
      - outputs/curves/autoencoder_ssim.png  (train + val SSIM)
      - outputs/autoencoder_preview_epoch_N.png
    """
    set_seed(train_config.seed)
    model.to(device)
    output_dir = ensure_output_dir(train_config.output_dir)
    train_loader, val_loader = build_train_val_dataloaders(
        data_config, train_config.batch_size, train_config.seed
    )
    train_eval_loader = DataLoader(
        train_loader.dataset,
        batch_size=train_config.batch_size,
        shuffle=False,
        num_workers=data_config.num_workers,
        pin_memory=data_config.pin_memory and torch.cuda.is_available(),
        drop_last=False,
    )
    optimizer = AdamW(model.parameters(), lr=train_config.learning_rate, weight_decay=train_config.weight_decay)
    scaler    = torch.amp.GradScaler("cuda", enabled=train_config.mixed_precision and device.type == "cuda")

    ae_params = count_parameters(model)
    dummy_img = torch.zeros(1, 3, data_config.image_size, data_config.image_size, device=device)
    ae_flops  = compute_flops(model, dummy_img)
    print(f"[Autoencoder Stats] {format_number(ae_params)} params  |  {format_number(ae_flops)} FLOPs/forward")

    epoch_losses:      list[float]             = []
    val_epoch_losses:  list[float]             = []
    train_psnr_scores: list[tuple[int, float]] = []
    train_ssim_scores: list[tuple[int, float]] = []
    val_psnr_scores:   list[tuple[int, float]] = []
    val_ssim_scores:   list[tuple[int, float]] = []
    best_val_loss     = math.inf
    best_val_ssim     = -math.inf
    best_val_epoch    = 0
    best_ssim_epoch   = 0
    best_model_state: dict[str, torch.Tensor] | None = None
    patience_counter  = 0

    model.train()
    for epoch in range(1, train_config.epochs + 1):
        step_losses: list[float]         = []
        last_recon:  torch.Tensor | None = None
        last_images: torch.Tensor | None = None

        progress = tqdm(train_loader, desc=f"autoencoder epoch {epoch}/{train_config.epochs}")
        for step, (images, _) in enumerate(progress, start=1):
            images = images.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,
                                enabled=train_config.mixed_precision and device.type == "cuda"):
                recon = model(images)
                loss  = F.mse_loss(recon, images)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), train_config.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            step_losses.append(loss.item())
            if step % train_config.log_every == 0:
                progress.set_postfix(loss=f"{loss.item():.4f}")

            last_recon  = recon.detach().cpu()
            last_images = images.detach().cpu()

        epoch_losses.append(sum(step_losses) / len(step_losses))

        # ── validation loop ───────────────────────────────────────────────────
        train_mse, train_psnr, train_ssim = _eval_reconstruction_on_loader(
            model, train_eval_loader, device, train_config.mixed_precision
        )
        val_mse, val_psnr, val_ssim = _eval_reconstruction_on_loader(
            model, val_loader, device, train_config.mixed_precision
        )
        val_epoch_losses.append(val_mse)
        train_psnr_scores.append((epoch, train_psnr))
        train_ssim_scores.append((epoch, train_ssim))
        val_psnr_scores.append((epoch, val_psnr))
        val_ssim_scores.append((epoch, val_ssim))
        model.train()

        val_loss = val_epoch_losses[-1]
        print(
            f"  epoch {epoch}: "
            f"train_loss={epoch_losses[-1]:.4f}  train_eval_mse={train_mse:.4f}  "
            f"train_PSNR={train_psnr:.2f} dB  train_SSIM={train_ssim:.4f}  "
            f"val_loss={val_loss:.4f}  val_PSNR={val_psnr:.2f} dB  val_SSIM={val_ssim:.4f}"
        )

        # ── best checkpoint by val MSE + early stopping ──────────────────────
        if val_loss < best_val_loss:
            best_val_loss    = val_loss
            best_val_epoch   = epoch
            best_model_state = deepcopy(model.state_dict())
            patience_counter = 0
            save_checkpoint(
                _make_ae_checkpoint(
                    epoch, model, autoencoder_config, data_config, train_config,
                    val_loss=val_loss, val_psnr_db=val_psnr, val_ssim=val_ssim,
                ),
                output_dir / "best_autoencoder.pt",
            )
            should_stop = False
        else:
            patience_counter += 1
            should_stop = train_config.patience > 0 and patience_counter >= train_config.patience
            if should_stop:
                print(f"  Early stopping: val loss has not improved for {patience_counter} epochs.")

        if math.isfinite(val_ssim) and val_ssim > best_val_ssim:
            best_val_ssim   = val_ssim
            best_ssim_epoch = epoch
            save_checkpoint(
                _make_ae_checkpoint(
                    epoch, model, autoencoder_config, data_config, train_config,
                    val_loss=val_loss, val_psnr_db=val_psnr, val_ssim=val_ssim,
                ),
                output_dir / "best_autoencoder_ssim.pt",
            )

        if epoch % train_config.save_every == 0 or epoch == train_config.epochs or should_stop:
            if last_recon is not None and last_images is not None:
                n        = min(16, last_recon.shape[0])
                psnr_val = psnr(last_recon[:n], last_images[:n])
                ssim_val = ssim(last_recon[:n], last_images[:n])
                print(f"  epoch {epoch}: preview PSNR={psnr_val:.2f} dB  preview SSIM={ssim_val:.4f}")

            preview = last_recon[:16] if last_recon is not None else recon.detach().cpu()[:16]
            save_image_grid(preview, output_dir / f"autoencoder_preview_epoch_{epoch}.png")

            save_checkpoint(
                _make_ae_checkpoint(epoch, model, autoencoder_config, data_config, train_config),
                output_dir / "autoencoder.pt",
            )

        if should_stop:
            break

    # ── test set evaluation ───────────────────────────────────────────────────
    test_loader = build_dataloader(data_config, batch_size=train_config.batch_size, train=False)
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    test_mse, test_psnr_db, test_ssim = _eval_reconstruction_on_loader(
        model, test_loader, device, train_config.mixed_precision
    )
    best_val_epoch = best_val_epoch or (val_epoch_losses.index(min(val_epoch_losses)) + 1)
    print(f"\n[Autoencoder Final Results]")
    print(f"  Best val epoch : {best_val_epoch}  (val_loss={min(val_epoch_losses):.4f})")
    if best_ssim_epoch:
        print(f"  Best SSIM epoch: {best_ssim_epoch}  (val_ssim={best_val_ssim:.4f})")
    print(f"  Test MSE       : {test_mse:.4f}")
    print(f"  Test PSNR      : {test_psnr_db:.2f} dB")
    print(f"  Test SSIM      : {test_ssim:.4f}")
    print(f"  Best checkpoint: {output_dir / 'best_autoencoder.pt'}")

    # ── post-training artefacts ───────────────────────────────────────────────
    plot_loss_curve(
        epoch_losses,
        output_dir / "curves" / "autoencoder_loss.png",
        val_losses=val_epoch_losses,
        title="Autoencoder Training Loss (MSE)",
    )
    plot_psnr_curve(
        train_psnr_scores,
        output_dir / "curves" / "autoencoder_psnr.png",
        val_psnr_scores=val_psnr_scores,
    )
    plot_ssim_curve(
        train_ssim_scores,
        output_dir / "curves" / "autoencoder_ssim.png",
        val_ssim_scores=val_ssim_scores,
    )
    save_metrics_json(
        {
            "epoch_losses":     epoch_losses,
            "val_epoch_losses": val_epoch_losses,
            "train_psnr_scores": [{"epoch": e, "psnr_db": p} for e, p in train_psnr_scores],
            "train_ssim_scores": [{"epoch": e, "ssim": s} for e, s in train_ssim_scores],
            "val_psnr_scores":  [{"epoch": e, "psnr_db": p} for e, p in val_psnr_scores],
            "val_ssim_scores":  [{"epoch": e, "ssim": s} for e, s in val_ssim_scores],
            "psnr_scores":      [{"epoch": e, "psnr_db": p} for e, p in train_psnr_scores],
            "ssim_scores":      [{"epoch": e, "ssim": s} for e, s in train_ssim_scores],
            "best_val_epoch":   best_val_epoch,
            "best_val_loss":    min(val_epoch_losses),
            "best_ssim_epoch":  best_ssim_epoch or None,
            "best_val_ssim":    best_val_ssim if math.isfinite(best_val_ssim) else None,
            "test_mse":         test_mse,
            "test_psnr_db":     test_psnr_db,
            "test_ssim":        test_ssim,
        },
        output_dir / "metrics" / "autoencoder_metrics.json",
    )

    save_json(dataclass_to_dict(autoencoder_config), output_dir / "autoencoder_config.json")
    return output_dir / "autoencoder.pt"


# ── diffusion training ────────────────────────────────────────────────────────

def train_diffusion(
    autoencoder: CompactAutoencoder,
    denoiser: CompactLatentUNet,
    data_config: DataConfig,
    train_config: TrainingConfig,
    diffusion_config: DiffusionConfig,
    device: torch.device,
    resume_checkpoint: str | Path | None = None,
) -> Path:
    """Train the latent denoiser with the autoencoder frozen.

    Tracked metrics (saved to outputs/metrics/diffusion_metrics.json):
      - per-epoch MSE noise-prediction train and val loss
      - FID  every _FID_EVERY epochs (Ho et al. 2020 primary metric)
      - IS   every _FID_EVERY epochs (Salimans et al. 2016)

    Saved artefacts:
      - outputs/best_diffusion_val.pt        (best val noise-pred MSE)
      - outputs/best_diffusion_fid.pt        (best FID)
      - outputs/diffusion.pt                 (periodic checkpoint)
      - outputs/curves/diffusion_loss.png    (train + val on same axes)
      - outputs/curves/fid_curve.png
      - outputs/curves/inception_score_curve.png
      - outputs/samples/diffusion_epoch_NNNN.png
    """
    set_seed(train_config.seed)
    autoencoder.to(device).eval()
    denoiser.to(device).train()
    for p in autoencoder.parameters():
        p.requires_grad = False

    output_dir = ensure_output_dir(train_config.output_dir)
    train_loader, val_loader = build_train_val_dataloaders(
        data_config, train_config.batch_size, train_config.seed
    )
    scheduler    = DDPMScheduler(diffusion_config).to(device)
    optimizer    = AdamW(denoiser.parameters(), lr=train_config.learning_rate,
                         weight_decay=train_config.weight_decay)
    lr_scheduler = CosineAnnealingLR(
        optimizer,
        T_max=max(train_config.epochs, 1),
        eta_min=train_config.min_learning_rate,
    )
    scaler       = torch.amp.GradScaler("cuda", enabled=train_config.mixed_precision and device.type == "cuda")
    ema_denoiser = _build_ema_model(denoiser).to(device)

    # ── latent geometry ───────────────────────────────────────────────────────
    num_downsample_layers    = sum(1 for m in autoencoder.encoder.modules() if isinstance(m, Downsample))
    latent_downsample_factor = 2 ** num_downsample_layers
    latent_spatial           = max(data_config.image_size // latent_downsample_factor, 1)

    # ── print / save full model stats before training begins ─────────────────
    log_model_stats(
        autoencoder, denoiser,
        image_size      = data_config.image_size,
        latent_spatial  = latent_spatial,
        latent_channels = diffusion_config.latent_channels,
        output_dir      = output_dir,
        device          = device,
    )

    epoch_losses:     list[float]                    = []
    val_epoch_losses: list[float]                    = []
    fid_scores:       list[tuple[int, float]]        = []
    is_scores:        list[tuple[int, float, float]] = []
    lr_history:       list[float]                    = []
    best_fid         = math.inf
    best_val_loss    = math.inf
    patience_counter = 0
    start_epoch      = 1

    if resume_checkpoint:
        resume_path = Path(resume_checkpoint)
        if not resume_path.exists():
            raise FileNotFoundError(f"Diffusion resume checkpoint not found: {resume_path}")

        resume_state = torch.load(resume_path, map_location=device, weights_only=True)
        denoiser.load_state_dict(resume_state["model_state"])
        ema_denoiser.load_state_dict(resume_state.get("ema_model_state", resume_state["model_state"]))
        if "optimizer_state" in resume_state:
            optimizer.load_state_dict(resume_state["optimizer_state"])
        if "lr_scheduler_state" in resume_state:
            lr_scheduler.load_state_dict(resume_state["lr_scheduler_state"])

        start_epoch = int(resume_state.get("epoch", 0)) + 1
        metrics_path = output_dir / "metrics" / "diffusion_metrics.json"
        if metrics_path.exists():
            with metrics_path.open("r", encoding="utf-8") as handle:
                previous_metrics = json.load(handle)
            epoch_losses.extend(previous_metrics.get("epoch_losses", []))
            val_epoch_losses.extend(previous_metrics.get("val_epoch_losses", []))
            lr_history.extend(previous_metrics.get("learning_rates", []))
            fid_scores.extend(
                (item["epoch"], item["fid"])
                for item in previous_metrics.get("fid_scores", [])
            )
            is_scores.extend(
                (item["epoch"], item["is_mean"], item["is_std"])
                for item in previous_metrics.get("is_scores", [])
            )
            best_fid = min((score for _, score in fid_scores if math.isfinite(score)), default=math.inf)
            best_val_loss = min(val_epoch_losses, default=math.inf)

        print(f"  Resuming diffusion from {resume_path} at epoch {start_epoch}.")

    # reusable test-set loader for FID real-image collection
    fid_loader = build_dataloader(data_config, batch_size=64, train=False, shuffle=False)

    (output_dir / "samples").mkdir(parents=True, exist_ok=True)

    for epoch in range(start_epoch, train_config.epochs + 1):
        step_losses: list[float] = []
        progress = tqdm(train_loader, desc=f"diffusion epoch {epoch}/{train_config.epochs}")

        for step, (images, _) in enumerate(progress, start=1):
            images = images.to(device)
            optimizer.zero_grad(set_to_none=True)

            with torch.no_grad():
                latents = autoencoder.encode(images)

            noise     = torch.randn_like(latents)
            timesteps = torch.randint(
                0, diffusion_config.timesteps,
                (latents.shape[0],), device=device, dtype=torch.long,
            )
            noisy_latents = scheduler.add_noise(latents, noise, timesteps)

            with torch.autocast(device_type=device.type,
                                enabled=train_config.mixed_precision and device.type == "cuda"):
                prediction = denoiser(noisy_latents, timesteps)
                loss       = F.mse_loss(prediction, noise)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(denoiser.parameters(), train_config.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            _update_ema_model(ema_denoiser, denoiser, train_config.ema_decay)

            step_losses.append(loss.item())
            if step % train_config.log_every == 0:
                progress.set_postfix(loss=f"{loss.item():.4f}")

        epoch_loss = sum(step_losses) / len(step_losses)
        current_lr = optimizer.param_groups[0]["lr"]
        epoch_losses.append(epoch_loss)
        lr_history.append(current_lr)
        lr_scheduler.step()

        # ── validation loop ───────────────────────────────────────────────────
        denoiser.eval()
        val_loss_sum = 0.0
        val_count = 0
        with torch.no_grad():
            for imgs, _ in val_loader:
                imgs    = imgs.to(device)
                latents = autoencoder.encode(imgs)
                batch_size = imgs.shape[0]
                noise   = torch.randn_like(latents)
                t       = torch.randint(
                    0,
                    diffusion_config.timesteps,
                    (batch_size,),
                    device=device,
                    dtype=torch.long,
                )
                noisy   = scheduler.add_noise(latents, noise, t)
                with torch.autocast(device_type=device.type,
                                    enabled=train_config.mixed_precision and device.type == "cuda"):
                    pred = denoiser(noisy, t)
                val_loss_sum += F.mse_loss(pred.float(), noise.float()).item() * batch_size
                val_count += batch_size
        val_epoch_losses.append(val_loss_sum / max(val_count, 1))
        denoiser.train()

        val_loss = val_epoch_losses[-1]
        print(
            f"  epoch {epoch}: train={epoch_loss:.4f}  "
            f"val={val_loss:.4f}  lr={current_lr:.6f}"
        )

        # ── best checkpoint by val noise-pred MSE + early stopping ──────────
        if val_loss < best_val_loss:
            best_val_loss    = val_loss
            patience_counter = 0
            save_checkpoint(
                _make_diff_checkpoint(
                    epoch, denoiser, ema_denoiser, diffusion_config, data_config, train_config,
                    val_loss=val_loss,
                ),
                output_dir / "best_diffusion_val.pt",
            )
            should_stop = False
        else:
            patience_counter += 1
            should_stop = train_config.patience > 0 and patience_counter >= train_config.patience
            if should_stop:
                print(f"  Early stopping: val loss has not improved for {patience_counter} epochs.")

        do_checkpoint = epoch % train_config.save_every == 0 or epoch == train_config.epochs or should_stop
        do_fid        = epoch % _FID_EVERY == 0 or epoch == train_config.epochs or should_stop

        # ── checkpoint + sample grid ─────────────────────────────────────────
        if do_checkpoint:
            save_checkpoint(
                _make_diff_checkpoint(
                    epoch, denoiser, ema_denoiser, diffusion_config, data_config, train_config,
                    optimizer_state=optimizer.state_dict(),
                    lr_scheduler_state=lr_scheduler.state_dict(),
                ),
                output_dir / "diffusion.pt",
            )
            grid_imgs = sample_images(
                autoencoder, ema_denoiser, diffusion_config,
                _SAMPLE_GRID_N, data_config.image_size, latent_downsample_factor, device,
            )
            ema_denoiser.eval()
            save_image_grid(
                grid_imgs,
                output_dir / "samples" / f"diffusion_epoch_{epoch:04d}.png",
            )

        # ── FID + IS evaluation ───────────────────────────────────────────────
        if do_fid:
            fake_imgs = sample_images(
                autoencoder, ema_denoiser, diffusion_config,
                _NUM_FID_SAMPLES, data_config.image_size, latent_downsample_factor, device,
            ).cpu()
            ema_denoiser.eval()

            real_imgs       = _collect_real_images(fid_loader, _NUM_FID_SAMPLES)
            fid_val         = compute_fid(real_imgs, fake_imgs, device)
            is_mean, is_std = compute_inception_score(fake_imgs, device)
            fid_scores.append((epoch, fid_val))
            is_scores.append((epoch, is_mean, is_std))
            if math.isfinite(fid_val) and fid_val < best_fid:
                best_fid = fid_val
                save_checkpoint(
                    _make_diff_checkpoint(
                        epoch, denoiser, ema_denoiser, diffusion_config, data_config, train_config,
                        best_fid=fid_val,
                    ),
                    output_dir / "best_diffusion_fid.pt",
                )
            print(f"  [eval] epoch {epoch}:  FID={fid_val:.2f}  IS={is_mean:.2f}±{is_std:.2f}")

        if should_stop:
            break

    # ── best epoch reporting ──────────────────────────────────────────────────
    best_val_epoch = val_epoch_losses.index(min(val_epoch_losses)) + 1
    print(f"\n[Diffusion Final Results]")
    print(f"  Best val epoch      : {best_val_epoch}  (val_loss={min(val_epoch_losses):.4f})")
    if math.isfinite(best_fid):
        print(f"  Best FID            : {best_fid:.2f}")
    print(f"  Best val checkpoint : {output_dir / 'best_diffusion_val.pt'}")
    print(f"  Best FID checkpoint : {output_dir / 'best_diffusion_fid.pt'}")

    # ── post-training artefacts ───────────────────────────────────────────────
    plot_loss_curve(
        epoch_losses,
        output_dir / "curves" / "diffusion_loss.png",
        val_losses=val_epoch_losses,
        title="Diffusion Training Loss (MSE noise prediction)",
    )
    plot_fid_curve(fid_scores, output_dir / "curves" / "fid_curve.png")
    plot_is_curve(is_scores,   output_dir / "curves" / "inception_score_curve.png")
    save_metrics_json(
        {
            "epoch_losses":     epoch_losses,
            "val_epoch_losses": val_epoch_losses,
            "learning_rates":   lr_history,
            "fid_scores":       [{"epoch": e, "fid": f}                  for e, f    in fid_scores],
            "is_scores":        [{"epoch": e, "is_mean": m, "is_std": s} for e, m, s in is_scores],
            "best_fid":         best_fid if math.isfinite(best_fid) else None,
            "best_val_epoch":   best_val_epoch,
            "best_val_loss":    min(val_epoch_losses),
        },
        output_dir / "metrics" / "diffusion_metrics.json",
    )

    save_json(dataclass_to_dict(diffusion_config), output_dir / "diffusion_config.json")
    return output_dir / "diffusion.pt"


# ── sampling ──────────────────────────────────────────────────────────────────

@torch.no_grad()
def sample_latents(
    denoiser: CompactLatentUNet,
    scheduler: DDPMScheduler,
    shape: tuple[int, int, int, int],
    device: torch.device,
) -> torch.Tensor:
    """Generate latent samples by iterating the DDPM reverse process."""
    denoiser.eval()
    latents = torch.randn(shape, device=device)
    for timestep in tqdm(range(scheduler.config.timesteps - 1, -1, -1), desc="sampling"):
        t          = torch.full((shape[0],), timestep, device=device, dtype=torch.long)
        noise_pred = denoiser(latents, t)
        latents    = scheduler.step(noise_pred, timestep, latents)
    return latents


@torch.no_grad()
def sample_images(
    autoencoder: CompactAutoencoder,
    denoiser: CompactLatentUNet,
    diffusion_config: DiffusionConfig,
    num_samples: int,
    image_size: int,
    latent_downsample_factor: int,
    device: torch.device,
) -> torch.Tensor:
    """Sample decoded images from the trained latent diffusion model."""
    scheduler      = DDPMScheduler(diffusion_config).to(device)
    autoencoder.to(device).eval()
    latent_spatial = max(image_size // latent_downsample_factor, 1)
    latents        = sample_latents(
        denoiser=denoiser.to(device),
        scheduler=scheduler,
        shape=(num_samples, diffusion_config.latent_channels, latent_spatial, latent_spatial),
        device=device,
    )
    return autoencoder.decode(latents).cpu()
