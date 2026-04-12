"""Training and sampling routines for the compact latent DDPM pipeline."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.optim import AdamW
from tqdm import tqdm

from .config import AutoencoderConfig, DataConfig, DiffusionConfig, TrainingConfig, dataclass_to_dict, ensure_output_dir
from .datasets import build_dataloader
from .diffusion import DDPMScheduler
from .models import CompactAutoencoder, CompactLatentUNet
from .utils import save_checkpoint, save_image_grid, save_json, set_seed


def train_autoencoder(
    model: CompactAutoencoder,
    data_config: DataConfig,
    train_config: TrainingConfig,
    autoencoder_config: AutoencoderConfig,
    device: torch.device,
) -> Path:
    """Train the autoencoder using reconstruction loss."""

    set_seed(train_config.seed)
    model.to(device)
    output_dir = ensure_output_dir(train_config.output_dir)
    loader = build_dataloader(data_config, batch_size=train_config.batch_size, train=True)
    optimizer = AdamW(model.parameters(), lr=train_config.learning_rate, weight_decay=train_config.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=train_config.mixed_precision and device.type == "cuda")

    model.train()
    for epoch in range(1, train_config.epochs + 1):
        progress = tqdm(loader, desc=f"autoencoder epoch {epoch}/{train_config.epochs}")
        for step, (images, _) in enumerate(progress, start=1):
            images = images.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=train_config.mixed_precision and device.type == "cuda"):
                recon = model(images)
                loss = F.mse_loss(recon, images)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), train_config.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            if step % train_config.log_every == 0:
                progress.set_postfix(loss=f"{loss.item():.4f}")

        if epoch % train_config.save_every == 0 or epoch == train_config.epochs:
            preview = recon[:16].detach().cpu()
            save_image_grid(preview, output_dir / f"autoencoder_preview_epoch_{epoch}.png")
            save_checkpoint(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "autoencoder_config": dataclass_to_dict(autoencoder_config),
                    "data_config": dataclass_to_dict(data_config),
                    "train_config": dataclass_to_dict(train_config),
                },
                output_dir / "autoencoder.pt",
            )

    save_json(dataclass_to_dict(autoencoder_config), output_dir / "autoencoder_config.json")
    return output_dir / "autoencoder.pt"


def train_diffusion(
    autoencoder: CompactAutoencoder,
    denoiser: CompactLatentUNet,
    data_config: DataConfig,
    train_config: TrainingConfig,
    diffusion_config: DiffusionConfig,
    device: torch.device,
) -> Path:
    """Train the latent denoiser with the autoencoder frozen."""

    set_seed(train_config.seed)
    autoencoder.to(device).eval()
    denoiser.to(device).train()
    for parameter in autoencoder.parameters():
        parameter.requires_grad = False

    output_dir = ensure_output_dir(train_config.output_dir)
    loader = build_dataloader(data_config, batch_size=train_config.batch_size, train=True)
    scheduler = DDPMScheduler(diffusion_config).to(device)
    optimizer = AdamW(denoiser.parameters(), lr=train_config.learning_rate, weight_decay=train_config.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=train_config.mixed_precision and device.type == "cuda")

    for epoch in range(1, train_config.epochs + 1):
        progress = tqdm(loader, desc=f"diffusion epoch {epoch}/{train_config.epochs}")
        for step, (images, _) in enumerate(progress, start=1):
            images = images.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                latents = autoencoder.encode(images)

            noise = torch.randn_like(latents)
            timesteps = torch.randint(0, diffusion_config.timesteps, (latents.shape[0],), device=device, dtype=torch.long)
            noisy_latents = scheduler.add_noise(latents, noise, timesteps)

            with torch.autocast(device_type=device.type, enabled=train_config.mixed_precision and device.type == "cuda"):
                prediction = denoiser(noisy_latents, timesteps)
                loss = F.mse_loss(prediction, noise)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(denoiser.parameters(), train_config.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            if step % train_config.log_every == 0:
                progress.set_postfix(loss=f"{loss.item():.4f}")

        if epoch % train_config.save_every == 0 or epoch == train_config.epochs:
            save_checkpoint(
                {
                    "epoch": epoch,
                    "model_state": denoiser.state_dict(),
                    "diffusion_config": dataclass_to_dict(diffusion_config),
                    "data_config": dataclass_to_dict(data_config),
                    "train_config": dataclass_to_dict(train_config),
                },
                output_dir / "diffusion.pt",
            )

    save_json(dataclass_to_dict(diffusion_config), output_dir / "diffusion_config.json")
    return output_dir / "diffusion.pt"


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
        t = torch.full((shape[0],), timestep, device=device, dtype=torch.long)
        noise_pred = denoiser(latents, t)
        latents = scheduler.step(noise_pred, timestep, latents)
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

    scheduler = DDPMScheduler(diffusion_config).to(device)
    autoencoder.to(device).eval()
    latent_spatial = max(image_size // latent_downsample_factor, 1)
    latents = sample_latents(
        denoiser=denoiser.to(device),
        scheduler=scheduler,
        shape=(num_samples, diffusion_config.latent_channels, latent_spatial, latent_spatial),
        device=device,
    )
    return autoencoder.decode(latents).cpu()
