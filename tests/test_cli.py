from __future__ import annotations

import unittest
from pathlib import Path

from latent_ddpm.cli import build_parser


class CliTests(unittest.TestCase):
    def test_train_defaults_are_report_configuration(self) -> None:
        args = build_parser().parse_args(["train", "--no-download"])

        self.assertEqual(args.run_dir, Path("runs/cifar10"))
        self.assertEqual(args.vae_multipliers, (1, 2))
        self.assertEqual(args.attention_levels, (0,))
        self.assertEqual(args.num_classes, 10)
        self.assertEqual(args.guidance, 1.75)
        self.assertEqual(args.vae_epochs, 120)
        self.assertEqual(args.diffusion_epochs, 500)

    def test_short_stage_commands_parse(self) -> None:
        parser = build_parser()

        self.assertEqual(parser.parse_args(["data"]).command, "data")
        self.assertEqual(parser.parse_args(["vae", "--no-download"]).command, "vae")
        self.assertEqual(parser.parse_args(["diffusion"]).command, "diffusion")
        self.assertEqual(parser.parse_args(["sample"]).command, "sample")
        self.assertEqual(parser.parse_args(["eval"]).command, "eval")


if __name__ == "__main__":
    unittest.main()
