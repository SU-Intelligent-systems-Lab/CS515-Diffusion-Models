"""Argument parsing and command dispatch for the project."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .config import AutoencoderConfig, DataConfig, DiffusionConfig, TrainingConfig
from .datasets import download_dataset
from .models import CompactAutoencoder, CompactLatentUNet
from .trainer import sample_images, train_autoencoder, train_diffusion
from .utils import resolve_device, save_image_grid


def build_parser() -> argparse.ArgumentParser:
    """Create the top-level CLI parser."""

    parser = argparse.ArgumentParser(description="Compact latent DDPM trainer and sampler.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--dataset", type=str, default="cifar10", choices=["cifar10", "fashion_mnist", "imagefolder"])
    common.add_argument("--root", type=str, default="./data")
    common.add_argument("--image-size", type=int, default=64)
    common.add_argument("--batch-size", type=int, default=64)
    common.add_argument("--epochs", type=int, default=20)
    common.add_argument("--lr", type=float, default=2e-4)
    common.add_argument("--weight-decay", type=float, default=1e-4)
    common.add_argument("--device", type=str, default="cuda")
    common.add_argument("--output-dir", type=str, default="./outputs")
    common.add_argument("--num-workers", type=int, default=2)
    common.add_argument("--image-folder-train", type=str, default="")
    common.add_argument("--image-folder-eval", type=str, default="")
    common.add_argument("--val-split", type=float, default=0.1)
    common.add_argument("--patience", type=int, default=15,
                        help="Early stopping: halt if val loss has not improved for this many epochs (0 = disabled).")

    download_parser = subparsers.add_parser("download-data", parents=[common], help="Download or prepare a dataset.")
    download_parser.add_argument("--force", action="store_true", help="Reserved for future dataset refresh logic.")

    ae_parser = subparsers.add_parser("train-autoencoder", parents=[common], help="Train the compact latent autoencoder.")
    ae_parser.add_argument("--latent-channels", type=int, default=4)
    ae_parser.add_argument("--ae-base-channels", type=int, default=64)
    ae_parser.add_argument("--ae-dropout", type=float, default=0.0)

    diff_parser = subparsers.add_parser("train-diffusion", parents=[common], help="Train the latent DDPM denoiser.")
    diff_parser.add_argument("--latent-channels", type=int, default=4)
    diff_parser.add_argument("--ae-base-channels", type=int, default=64)
    diff_parser.add_argument("--ae-dropout", type=float, default=0.0)
    diff_parser.add_argument("--unet-base-channels", type=int, default=96)
    diff_parser.add_argument("--timesteps", type=int, default=500)
    diff_parser.add_argument("--autoencoder-checkpoint", type=str, default="./outputs/autoencoder.pt")
    diff_parser.add_argument("--resume-checkpoint", type=str, default="")
    diff_parser.add_argument("--ema-decay", type=float, default=0.999)
    diff_parser.add_argument("--min-lr", type=float, default=2e-5)

    sample_parser = subparsers.add_parser("sample", parents=[common], help="Generate samples from trained checkpoints.")
    sample_parser.add_argument("--latent-channels", type=int, default=4)
    sample_parser.add_argument("--ae-base-channels", type=int, default=64)
    sample_parser.add_argument("--ae-dropout", type=float, default=0.0)
    sample_parser.add_argument("--unet-base-channels", type=int, default=96)
    sample_parser.add_argument("--timesteps", type=int, default=500)
    sample_parser.add_argument("--num-samples", type=int, default=16)
    sample_parser.add_argument("--autoencoder-checkpoint", type=str, default="./outputs/autoencoder.pt")
    sample_parser.add_argument("--diffusion-checkpoint", type=str, default="./outputs/diffusion.pt")
    sample_parser.add_argument("--output", type=str, default="./outputs/samples.png")

    return parser


def _build_data_config(args: argparse.Namespace) -> DataConfig:
    return DataConfig(
        dataset=args.dataset,
        root=args.root,
        image_size=args.image_size,
        num_workers=args.num_workers,
        image_folder_train=args.image_folder_train,
        image_folder_eval=args.image_folder_eval,
        val_split=args.val_split,
    )


def _build_training_config(args: argparse.Namespace) -> TrainingConfig:
    return TrainingConfig(
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        device=args.device,
        output_dir=args.output_dir,
        ema_decay=getattr(args, "ema_decay", 0.999),
        min_learning_rate=getattr(args, "min_lr", 2e-5),
        patience=args.patience,
    )


def _build_autoencoder_config(args: argparse.Namespace) -> AutoencoderConfig:
    return AutoencoderConfig(
        latent_channels=args.latent_channels,
        base_channels=args.ae_base_channels,
        dropout=args.ae_dropout,
    )


def _build_diffusion_config(args: argparse.Namespace) -> DiffusionConfig:
    return DiffusionConfig(
        latent_channels=args.latent_channels,
        base_channels=args.unet_base_channels,
        timesteps=args.timesteps,
    )


def run_cli(args: argparse.Namespace) -> None:
    """Dispatch a parsed CLI command."""

    data_config = _build_data_config(args)
    device = resolve_device(args.device)

    if args.command == "download-data":
        download_dataset(data_config)
        print(f"Dataset prepared in {data_config.root}")
        return

    training_config = _build_training_config(args)

    if args.command == "train-autoencoder":
        autoencoder_config = _build_autoencoder_config(args)
        autoencoder = CompactAutoencoder(autoencoder_config)
        checkpoint_path = train_autoencoder(autoencoder, data_config, training_config, autoencoder_config, device)
        print(f"Saved autoencoder checkpoint to {checkpoint_path}")
        return

    if args.command == "train-diffusion":
        autoencoder_config = _build_autoencoder_config(args)
        diffusion_config   = _build_diffusion_config(args)
        autoencoder = CompactAutoencoder(autoencoder_config)
        autoencoder_state = torch.load(args.autoencoder_checkpoint, map_location="cpu", weights_only=True)
        autoencoder.load_state_dict(autoencoder_state["model_state"])
        denoiser = CompactLatentUNet(diffusion_config)
        checkpoint_path = train_diffusion(
            autoencoder, denoiser, data_config, training_config, diffusion_config, device,
            resume_checkpoint=args.resume_checkpoint or None,
        )
        print(f"Saved diffusion checkpoint to {checkpoint_path}")
        return

    if args.command == "sample":
        autoencoder_config = _build_autoencoder_config(args)
        diffusion_config   = _build_diffusion_config(args)
        autoencoder = CompactAutoencoder(autoencoder_config)
        denoiser    = CompactLatentUNet(diffusion_config)
        autoencoder_state = torch.load(args.autoencoder_checkpoint, map_location="cpu", weights_only=True)
        diffusion_state   = torch.load(args.diffusion_checkpoint,   map_location="cpu", weights_only=True)
        autoencoder.load_state_dict(autoencoder_state["model_state"])
        denoiser.load_state_dict(diffusion_state.get("ema_model_state", diffusion_state["model_state"]))
        images = sample_images(
            autoencoder, denoiser, diffusion_config,
            args.num_samples, args.image_size,
            latent_downsample_factor=2 ** len(autoencoder_config.channel_multipliers),
            device=device,
        )
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        save_image_grid(images, output_path)
        print(f"Saved samples to {output_path}")
        return

    raise ValueError(f"Unsupported command: {args.command}")
