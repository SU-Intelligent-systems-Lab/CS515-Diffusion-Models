from __future__ import annotations

import unittest

import torch

from latent_ddpm.config import DiffusionConfig, VAEConfig
from latent_ddpm.diffusion import DDPMScheduler
from latent_ddpm.models import CompactLatentUNet, CompactVAE


class ModelTests(unittest.TestCase):
    def test_final_vae_and_unet_shapes(self) -> None:
        vae = CompactVAE(VAEConfig())
        images = torch.randn(2, 3, 32, 32)
        latents = vae.encode(images)

        self.assertEqual(latents.shape, (2, 8, 8, 8))
        self.assertEqual(vae.decode(latents).shape, images.shape)

        denoiser = CompactLatentUNet(DiffusionConfig())
        timesteps = torch.tensor([0, 999])
        labels = torch.tensor([0, 9])
        self.assertEqual(denoiser(latents, timesteps, labels).shape, latents.shape)

    def test_scheduler_add_noise_is_finite(self) -> None:
        scheduler = DDPMScheduler(DiffusionConfig())
        clean = torch.zeros(2, 8, 8, 8)
        noise = torch.randn_like(clean)
        timesteps = torch.tensor([0, 999])

        noisy = scheduler.add_noise(clean, noise, timesteps)
        self.assertEqual(noisy.shape, clean.shape)
        self.assertTrue(torch.isfinite(noisy).all())


if __name__ == "__main__":
    unittest.main()
