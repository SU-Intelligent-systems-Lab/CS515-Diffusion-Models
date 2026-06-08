"""Neural network modules for the compact VAE latent diffusion pipeline."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .config import DiffusionConfig, VAEConfig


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
    """Residual block used across the VAE and denoiser."""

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


class SelfAttention2d(nn.Module):
    """Spatial self-attention for small latent feature maps."""

    def __init__(self, channels: int, num_heads: int = 4) -> None:
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError(f"channels={channels} must be divisible by num_heads={num_heads}")
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.norm = nn.GroupNorm(8, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        """Apply attention across HxW positions and keep a residual path."""

        batch, channels, height, width = x.shape
        qkv = self.qkv(self.norm(x)).reshape(batch, 3, self.num_heads, self.head_dim, height * width)
        q, k, v = qkv.unbind(dim=1)
        scale = self.head_dim**-0.5
        attn = torch.softmax(torch.matmul(q.transpose(-2, -1), k) * scale, dim=-1)
        h = torch.matmul(attn, v.transpose(-2, -1)).transpose(-2, -1)
        h = h.reshape(batch, channels, height, width)
        return x + self.proj(h)


class CompactVAE(nn.Module):
    """Compact convolutional VAE used as the latent diffusion first stage."""

    def __init__(self, config: VAEConfig) -> None:
        super().__init__()
        self.config = config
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
                nn.Conv2d(current, config.latent_channels * 2, kernel_size=3, padding=1),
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

    def encode_moments(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Return posterior mean and log-variance for an image batch."""

        moments = self.encoder(x)
        mu, logvar = moments.chunk(2, dim=1)
        return mu, logvar.clamp(min=-30.0, max=20.0)

    def reparameterize(self, mu: Tensor, logvar: Tensor) -> Tensor:
        """Sample from the diagonal Gaussian posterior."""

        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def encode(self, x: Tensor, sample: bool = False) -> Tensor:
        """Encode images into latents; defaults to posterior means for stability."""

        mu, logvar = self.encode_moments(x)
        return self.reparameterize(mu, logvar) if sample else mu

    def decode(self, latents: Tensor) -> Tensor:
        """Decode latent tensors back into image space."""

        return self.decoder(latents)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Reconstruct an image and return posterior parameters."""

        mu, logvar = self.encode_moments(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar


class UNetBlock(nn.Module):
    """Stack of residual blocks at a fixed resolution."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_blocks: int,
        time_dim: int,
        dropout: float,
        use_attention: bool = False,
        attention_heads: int = 4,
    ) -> None:
        super().__init__()
        blocks: list[nn.Module] = []
        current = in_channels
        for _ in range(num_blocks):
            blocks.append(ResBlock(current, out_channels, dropout=dropout, time_dim=time_dim))
            current = out_channels
        self.blocks = nn.ModuleList(blocks)
        self.attention = SelfAttention2d(out_channels, attention_heads) if use_attention else nn.Identity()

    def forward(self, x: Tensor, time_emb: Tensor) -> Tensor:
        for block in self.blocks:
            x = block(x, time_emb)
        return self.attention(x)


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
        self.label_emb = nn.Embedding(config.num_classes + 1, self.time_dim) if config.num_classes > 0 else None
        self.input_conv = nn.Conv2d(config.latent_channels, channels[0], kernel_size=3, padding=1)

        self.down_blocks = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        current = channels[0]
        skips: list[int] = []
        attention_levels = set(config.attention_levels)
        for level, out_channels in enumerate(channels):
            self.down_blocks.append(
                UNetBlock(
                    current,
                    out_channels,
                    config.num_res_blocks,
                    self.time_dim,
                    config.dropout,
                    use_attention=level in attention_levels,
                    attention_heads=config.attention_heads,
                )
            )
            current = out_channels
            skips.append(current)
            if out_channels != channels[-1]:
                self.downsamples.append(Downsample(current))

        self.mid_block1 = ResBlock(current, current, dropout=config.dropout, time_dim=self.time_dim)
        self.mid_attention = SelfAttention2d(current, config.attention_heads) if config.mid_attention else nn.Identity()
        self.mid_block2 = ResBlock(current, current, dropout=config.dropout, time_dim=self.time_dim)

        self.up_blocks = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        num_levels = len(channels)
        for idx, out_channels in enumerate(reversed(channels)):
            level = num_levels - 1 - idx
            skip_channels = skips.pop()
            self.up_blocks.append(
                UNetBlock(
                    current + skip_channels,
                    out_channels,
                    config.num_res_blocks,
                    self.time_dim,
                    config.dropout,
                    use_attention=level in attention_levels,
                    attention_heads=config.attention_heads,
                )
            )
            current = out_channels
            if idx < len(self.downsamples):
                self.upsamples.append(Upsample(current))

        self.out_norm = nn.GroupNorm(8, current)
        self.out_act = nn.SiLU()
        self.out_conv = nn.Conv2d(current, config.latent_channels, kernel_size=3, padding=1)

    def forward(self, x: Tensor, timesteps: Tensor, labels: Tensor | None = None) -> Tensor:
        """Predict latent noise from a noisy latent input and timestep."""

        time_emb = timestep_embedding(timesteps, self.time_dim // 4)
        time_emb = self.time_mlp(time_emb)
        if self.label_emb is not None:
            if labels is None:
                labels = torch.full((x.shape[0],), self.config.num_classes, device=x.device, dtype=torch.long)
            time_emb = time_emb + self.label_emb(labels.long())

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
        h = self.mid_attention(h)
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

    vae: CompactVAE
    denoiser: CompactLatentUNet


def build_components(vae_config: VAEConfig, diffusion_config: DiffusionConfig) -> LatentDDPMComponents:
    """Construct the VAE and denoiser using aligned latent dimensions."""

    vae = CompactVAE(vae_config)
    denoiser = CompactLatentUNet(diffusion_config)
    return LatentDDPMComponents(vae=vae, denoiser=denoiser)
