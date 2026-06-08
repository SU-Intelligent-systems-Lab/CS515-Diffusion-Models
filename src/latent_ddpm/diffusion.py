"""DDPM/DDIM noise schedules and reverse-process utilities."""

from __future__ import annotations

from dataclasses import dataclass, field, fields

import torch
from torch import Tensor

from .config import DiffusionConfig


def _cosine_betas(timesteps: int, s: float = 0.008) -> Tensor:
    """Cosine schedule from Nichol and Dhariwal, clipped for stability."""

    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)
    alpha_cumprod = torch.cos(((x / timesteps) + s) / (1.0 + s) * torch.pi * 0.5) ** 2
    alpha_cumprod = alpha_cumprod / alpha_cumprod[0]
    betas = 1.0 - (alpha_cumprod[1:] / alpha_cumprod[:-1])
    return betas.clamp(min=1e-8, max=0.999)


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
        if self.config.schedule_type == "linear":
            self.betas = torch.linspace(self.config.beta_start, self.config.beta_end, self.config.timesteps)
        elif self.config.schedule_type == "cosine":
            self.betas = _cosine_betas(self.config.timesteps)
        else:
            raise ValueError(f"Unsupported schedule_type: {self.config.schedule_type}")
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

    def ddim_step(
        self,
        model_output: Tensor,
        timestep: int,
        prev_timestep: int,
        sample: Tensor,
        eta: float = 0.0,
    ) -> Tensor:
        """Perform one DDIM reverse step.

        eta=0 gives deterministic DDIM sampling; eta>0 injects controlled
        stochasticity while keeping the same selected timestep grid.
        """

        alpha_bar = self.alpha_cumprod[timestep]
        alpha_bar_prev = (
            self.alpha_cumprod[prev_timestep]
            if prev_timestep >= 0
            else torch.ones_like(alpha_bar)
        )
        pred_x0 = (sample - torch.sqrt(1.0 - alpha_bar) * model_output) / torch.sqrt(alpha_bar)
        pred_x0 = pred_x0.clamp(-10.0, 10.0)

        sigma = eta * torch.sqrt(
            ((1.0 - alpha_bar_prev) / (1.0 - alpha_bar))
            * (1.0 - alpha_bar / alpha_bar_prev)
        )
        direction_scale = torch.sqrt(torch.clamp(1.0 - alpha_bar_prev - sigma**2, min=0.0))
        prev_sample = torch.sqrt(alpha_bar_prev) * pred_x0 + direction_scale * model_output
        if eta > 0.0 and prev_timestep >= 0:
            prev_sample = prev_sample + sigma * torch.randn_like(sample)
        return prev_sample
