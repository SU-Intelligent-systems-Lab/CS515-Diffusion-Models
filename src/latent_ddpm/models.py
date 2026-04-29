"""Neural network modules for compact latent diffusion experiments."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .config import AutoencoderConfig, DiffusionConfig


def timestep_embedding(timesteps: Tensor, dim: int) -> Tensor:
    """Create sinusoidal timestep embeddings similar to common diffusion implementations."""

    half_dim = dim // 2
    exponent = -math.log(10_000.0) / max(half_dim - 1, 1)
    freqs = torch.exp(torch.arange(half_dim, device=timesteps.device) * exponent)
    args = timesteps.float().unsqueeze(1) * freqs.unsqueeze(0)
    embedding = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
    if dim % 2 == 1:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=1)
    return embedding


class ResBlock(nn.Module):
    """Residual block used across the autoencoder and denoiser."""

    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0, time_dim: int | None = None) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_channels)
        self.act = nn.SiLU()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.time_proj = nn.Linear(time_dim, out_channels) if time_dim is not None else None
        self.norm2 = nn.GroupNorm(8, out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.skip = nn.Conv2d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else nn.Identity()

    def forward(self, x: Tensor, time_emb: Tensor | None = None) -> Tensor:
        """Apply the residual block with optional timestep conditioning."""

        h = self.conv1(self.act(self.norm1(x)))
        if self.time_proj is not None and time_emb is not None:
            h = h + self.time_proj(self.act(time_emb)).unsqueeze(-1).unsqueeze(-1)
        h = self.conv2(self.dropout(self.act(self.norm2(h))))
        return h + self.skip(x)


class Downsample(nn.Module):
    """Halve spatial resolution using strided convolution."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(x)


class Upsample(nn.Module):
    """Double spatial resolution using nearest interpolation followed by convolution."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        x = nn.functional.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.conv(x)


class CompactAutoencoder(nn.Module):
    """Small convolutional autoencoder used to create a trainable latent space."""

    def __init__(self, config: AutoencoderConfig) -> None:
        super().__init__()
        channels = [config.base_channels * mult for mult in config.channel_multipliers]

        encoder_layers: list[nn.Module] = [nn.Conv2d(config.in_channels, channels[0], kernel_size=3, padding=1)]
        current = channels[0]
        for next_channels in channels:
            encoder_layers.append(ResBlock(current, next_channels, dropout=config.dropout))
            encoder_layers.append(Downsample(next_channels))
            current = next_channels
        encoder_layers.extend(
            [
                ResBlock(current, current, dropout=config.dropout),
                nn.GroupNorm(8, current),
                nn.SiLU(),
                nn.Conv2d(current, config.latent_channels, kernel_size=3, padding=1),
            ]
        )
        self.encoder = nn.Sequential(*encoder_layers)

        decoder_layers: list[nn.Module] = [nn.Conv2d(config.latent_channels, current, kernel_size=3, padding=1)]
        decoder_layers.append(ResBlock(current, current, dropout=config.dropout))
        for next_channels in reversed(channels):
            decoder_layers.append(Upsample(current))
            decoder_layers.append(ResBlock(current, next_channels, dropout=config.dropout))
            current = next_channels
        decoder_layers.extend(
            [
                nn.GroupNorm(8, current),
                nn.SiLU(),
                nn.Conv2d(current, config.in_channels, kernel_size=3, padding=1),
                nn.Tanh(),
            ]
        )
        self.decoder = nn.Sequential(*decoder_layers)

    def encode(self, x: Tensor) -> Tensor:
        """Encode images into a compact latent tensor."""

        return self.encoder(x)

    def decode(self, latents: Tensor) -> Tensor:
        """Decode latent tensors back into image space."""

        return self.decoder(latents)

    def forward(self, x: Tensor) -> Tensor:
        """Reconstruct an image through the latent bottleneck."""

        return self.decode(self.encode(x))


class UNetBlock(nn.Module):
    """Stack of residual blocks at a fixed resolution."""

    def __init__(self, in_channels: int, out_channels: int, num_blocks: int, time_dim: int) -> None:
        super().__init__()
        blocks: list[nn.Module] = []
        current = in_channels
        for _ in range(num_blocks):
            blocks.append(ResBlock(current, out_channels, time_dim=time_dim))
            current = out_channels
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x: Tensor, time_emb: Tensor) -> Tensor:
        for block in self.blocks:
            x = block(x, time_emb)
        return x


class CompactLatentUNet(nn.Module):
    """Small UNet denoiser for latent-space diffusion training."""

    def __init__(self, config: DiffusionConfig) -> None:
        super().__init__()
        self.config = config
        self.time_dim = config.base_channels * 4
        channels = [config.base_channels * mult for mult in config.channel_multipliers]

        self.time_mlp = nn.Sequential(
            nn.Linear(self.time_dim // 4, self.time_dim),
            nn.SiLU(),
            nn.Linear(self.time_dim, self.time_dim),
        )
        self.input_conv = nn.Conv2d(config.latent_channels, channels[0], kernel_size=3, padding=1)

        self.down_blocks = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        current = channels[0]
        skips: list[int] = []
        for out_channels in channels:
            self.down_blocks.append(UNetBlock(current, out_channels, config.num_res_blocks, self.time_dim))
            current = out_channels
            skips.append(current)
            if out_channels != channels[-1]:
                self.downsamples.append(Downsample(current))

        self.mid_block1 = ResBlock(current, current, time_dim=self.time_dim)
        self.mid_block2 = ResBlock(current, current, time_dim=self.time_dim)

        self.up_blocks = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        for idx, out_channels in enumerate(reversed(channels)):
            skip_channels = skips.pop()
            self.up_blocks.append(UNetBlock(current + skip_channels, out_channels, config.num_res_blocks, self.time_dim))
            current = out_channels
            if idx < len(self.downsamples):
                self.upsamples.append(Upsample(current))

        self.out_norm = nn.GroupNorm(8, current)
        self.out_act = nn.SiLU()
        self.out_conv = nn.Conv2d(current, config.latent_channels, kernel_size=3, padding=1)

    def forward(self, x: Tensor, timesteps: Tensor) -> Tensor:
        """Predict latent noise from a noisy latent input and timestep."""

        time_emb = timestep_embedding(timesteps, self.time_dim // 4)
        time_emb = self.time_mlp(time_emb)

        h = self.input_conv(x)
        residuals: list[Tensor] = []
        downsample_idx = 0
        for block in self.down_blocks:
            h = block(h, time_emb)
            residuals.append(h)
            if downsample_idx < len(self.downsamples):
                h = self.downsamples[downsample_idx](h)
                downsample_idx += 1

        h = self.mid_block1(h, time_emb)
        h = self.mid_block2(h, time_emb)

        upsample_idx = 0
        for block in self.up_blocks:
            skip = residuals.pop()
            if h.shape[-2:] != skip.shape[-2:]:
                h = self.upsamples[upsample_idx](h)
                upsample_idx += 1
            h = torch.cat([h, skip], dim=1)
            h = block(h, time_emb)

        return self.out_conv(self.out_act(self.out_norm(h)))


@dataclass(slots=True)
class LatentDDPMComponents:
    """Convenient container for the main trainable modules."""

    autoencoder: CompactAutoencoder
    denoiser: CompactLatentUNet


def build_components(autoencoder_config: AutoencoderConfig, diffusion_config: DiffusionConfig) -> LatentDDPMComponents:
    """Construct the autoencoder and denoiser using aligned latent dimensions."""

    autoencoder = CompactAutoencoder(autoencoder_config)
    denoiser = CompactLatentUNet(diffusion_config)
    return LatentDDPMComponents(autoencoder=autoencoder, denoiser=denoiser)
