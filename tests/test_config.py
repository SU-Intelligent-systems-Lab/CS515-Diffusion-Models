from __future__ import annotations

import unittest

from latent_ddpm.config import DiffusionConfig, ExperimentConfig, TrainingConfig, VAEConfig


class ConfigTests(unittest.TestCase):
    def test_cifar10_preset_matches_final_architecture(self) -> None:
        config = ExperimentConfig.cifar10()

        self.assertEqual(config.vae.channel_multipliers, (1, 2))
        self.assertEqual(config.vae.latent_channels, 8)
        self.assertEqual(config.diffusion.attention_levels, (0,))
        self.assertTrue(config.diffusion.mid_attention)
        self.assertEqual(config.diffusion.num_classes, 10)
        self.assertEqual(config.diffusion_training.guidance_scale, 1.75)

    def test_checkpoint_mappings_restore_tuples(self) -> None:
        vae = VAEConfig.from_mapping({"channel_multipliers": [1, 2]})
        diffusion = DiffusionConfig.from_mapping(
            {
                "channel_multipliers": [1, 2, 2],
                "attention_levels": [0],
            }
        )

        self.assertEqual(vae.channel_multipliers, (1, 2))
        self.assertEqual(diffusion.channel_multipliers, (1, 2, 2))
        self.assertEqual(diffusion.attention_levels, (0,))

    def test_invalid_training_batch_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "batch_size"):
            TrainingConfig(batch_size=0)


if __name__ == "__main__":
    unittest.main()
