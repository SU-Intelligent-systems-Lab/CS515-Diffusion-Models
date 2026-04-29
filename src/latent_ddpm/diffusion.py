"""DDPM noise schedule and sampling utilities."""

from __future__ import annotations

from dataclasses import dataclass, field, fields

import torch
from torch import Tensor

from .config import DiffusionConfig


@dataclass(slots=True)
class DDPMScheduler:
    """Classic DDPM scheduler for training and ancestral sampling."""

    config: DiffusionConfig
    betas: Tensor = field(init=False, repr=False)
    alphas: Tensor = field(init=False, repr=False)
    alpha_cumprod: Tensor = field(init=False, repr=False)
    alpha_cumprod_prev: Tensor = field(init=False, repr=False)
    sqrt_alpha_cumprod: Tensor = field(init=False, repr=False)
    sqrt_one_minus_alpha_cumprod: Tensor = field(init=False, repr=False)
    posterior_variance: Tensor = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.betas = torch.linspace(self.config.beta_start, self.config.beta_end, self.config.timesteps)
        self.alphas = 1.0 - self.betas
        self.alpha_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alpha_cumprod_prev = torch.cat([torch.ones(1), self.alpha_cumprod[:-1]], dim=0)
        self.sqrt_alpha_cumprod = torch.sqrt(self.alpha_cumprod)
        self.sqrt_one_minus_alpha_cumprod = torch.sqrt(1.0 - self.alpha_cumprod)
        self.posterior_variance = self.betas * (1.0 - self.alpha_cumprod_prev) / (1.0 - self.alpha_cumprod)

    def to(self, device: torch.device) -> "DDPMScheduler":
        """Move precomputed scheduler tensors onto a device."""

        for tensor_field in fields(self):
            name = tensor_field.name
            value = getattr(self, name)
            if isinstance(value, Tensor):
                setattr(self, name, value.to(device))
        return self

    def add_noise(self, clean: Tensor, noise: Tensor, timesteps: Tensor) -> Tensor:
        """Sample the forward process q(x_t | x_0)."""

        sqrt_alpha = self.sqrt_alpha_cumprod[timesteps].view(-1, 1, 1, 1)
        sqrt_one_minus = self.sqrt_one_minus_alpha_cumprod[timesteps].view(-1, 1, 1, 1)
        return sqrt_alpha * clean + sqrt_one_minus * noise

    def step(self, model_output: Tensor, timestep: int, sample: Tensor) -> Tensor:
        """Perform one reverse diffusion step."""

        beta = self.betas[timestep]
        alpha = self.alphas[timestep]
        alpha_bar = self.alpha_cumprod[timestep]
        coef = (1.0 - alpha) / torch.sqrt(1.0 - alpha_bar)
        mean = (sample - coef * model_output) / torch.sqrt(alpha)
        if timestep == 0:
            return mean
        noise = torch.randn_like(sample)
        variance = torch.sqrt(self.posterior_variance[timestep]) * noise
        return mean + variance
