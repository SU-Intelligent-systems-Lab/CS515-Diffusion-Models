"""Command-line interface for the compact CIFAR-10 latent diffusion project."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import torch

from .config import DataConfig, DiffusionConfig, TrainingConfig, VAEConfig
from .datasets import download_dataset
from .models import CompactLatentUNet, CompactVAE
from .trainer import (
    compute_latent_stats,
    evaluate_diffusion,
    load_latent_stats,
    sample_images,
    train_diffusion,
    train_vae,
)
from .utils import resolve_device, save_image_grid

DEFAULT_RUN_DIR = Path("runs/cifar10")


def _tuple_ints(value: str) -> tuple[int, ...]:
    try:
        result = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from error
    if not result:
        raise argparse.ArgumentTypeError("expected at least one integer")
    return result


def _path(value: str) -> Path:
    return Path(value).expanduser()


def _add_data_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("data")
    group.add_argument("--dataset", choices=("cifar10", "fashion_mnist", "imagefolder"), default="cifar10")
    group.add_argument("--data-dir", type=_path, default=Path("data"))
    group.add_argument("--image-size", type=int, default=32)
    group.add_argument("--num-workers", type=int, default=0)
    group.add_argument("--val-split", type=float, default=0.1)
    group.add_argument("--image-folder-train", default="")
    group.add_argument("--image-folder-eval", default="")
    group.add_argument("--random-flip", action=argparse.BooleanOptionalAction, default=True)


def _add_run_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("runtime")
    group.add_argument("--run-dir", type=_path, default=DEFAULT_RUN_DIR)
    group.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")


def _add_train_runtime_args(parser: argparse.ArgumentParser) -> None:
    _add_run_args(parser)
    group = parser.add_argument_group("optimization")
    group.add_argument("--seed", type=int, default=42)
    group.add_argument("--batch-size", type=int, default=64)
    group.add_argument("--grad-accum", type=int, default=2)
    group.add_argument("--mixed-precision", action=argparse.BooleanOptionalAction, default=True)


def _add_vae_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("VAE")
    group.add_argument("--latent-channels", type=int, default=8)
    group.add_argument("--vae-base", type=int, default=64)
    group.add_argument("--vae-multipliers", type=_tuple_ints, default=(1, 2))
    group.add_argument("--vae-dropout", type=float, default=0.05)
    group.add_argument("--kl-weight", type=float, default=1e-3)
    group.add_argument("--kl-warmup", type=int, default=20)
    group.add_argument("--l1-weight", type=float, default=0.5)
    group.add_argument("--ssim-weight", type=float, default=0.05)


def _add_diffusion_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("diffusion")
    group.add_argument("--unet-base", type=int, default=128)
    group.add_argument("--unet-multipliers", type=_tuple_ints, default=(1, 2, 2))
    group.add_argument("--res-blocks", type=int, default=2)
    group.add_argument("--dropout", type=float, default=0.1)
    group.add_argument("--attention-levels", type=_tuple_ints, default=(0,))
    group.add_argument("--attention-heads", type=int, default=4)
    group.add_argument("--mid-attention", action=argparse.BooleanOptionalAction, default=True)
    group.add_argument("--num-classes", type=int, default=10)
    group.add_argument("--class-dropout", type=float, default=0.1)
    group.add_argument("--timesteps", type=int, default=1000)
    group.add_argument("--schedule", choices=("cosine", "linear"), default="cosine")


def _add_sampling_args(parser: argparse.ArgumentParser, *, final: bool = False) -> None:
    group = parser.add_argument_group("sampling")
    group.add_argument("--method", choices=("ddim", "ddpm"), default="ddim")
    group.add_argument("--steps", type=int, default=250 if final else 100)
    group.add_argument("--guidance", type=float, default=1.75)


def _data_config(args: argparse.Namespace) -> DataConfig:
    return DataConfig(
        dataset=args.dataset,
        root=str(args.data_dir),
        image_size=args.image_size,
        num_workers=args.num_workers,
        image_folder_train=args.image_folder_train,
        image_folder_eval=args.image_folder_eval,
        val_split=args.val_split,
        random_flip=args.random_flip,
    )


def _vae_config(args: argparse.Namespace) -> VAEConfig:
    return VAEConfig(
        latent_channels=args.latent_channels,
        base_channels=args.vae_base,
        channel_multipliers=args.vae_multipliers,
        dropout=args.vae_dropout,
        kl_weight=args.kl_weight,
        kl_warmup_epochs=args.kl_warmup,
        l1_weight=args.l1_weight,
        ssim_weight=args.ssim_weight,
    )


def _diffusion_config(args: argparse.Namespace, latent_channels: int = 8) -> DiffusionConfig:
    return DiffusionConfig(
        latent_channels=latent_channels,
        base_channels=args.unet_base,
        channel_multipliers=args.unet_multipliers,
        num_res_blocks=args.res_blocks,
        dropout=args.dropout,
        attention_levels=args.attention_levels,
        attention_heads=args.attention_heads,
        mid_attention=args.mid_attention,
        num_classes=args.num_classes,
        class_dropout=args.class_dropout,
        timesteps=args.timesteps,
        schedule_type=args.schedule,
    )


def _training_config(
    args: argparse.Namespace,
    *,
    epochs: int,
    learning_rate: float,
    eval_every: int,
    sample_steps: int = 100,
) -> TrainingConfig:
    return TrainingConfig(
        seed=args.seed,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum,
        epochs=epochs,
        learning_rate=learning_rate,
        mixed_precision=args.mixed_precision,
        device=args.device,
        output_dir=str(args.run_dir),
        save_every=args.save_every,
        eval_every=eval_every,
        fid_samples=getattr(args, "fid_samples", 1024),
        sample_grid_n=getattr(args, "grid_size", 40),
        sample_method=getattr(args, "method", "ddim"),
        sample_steps=sample_steps,
        guidance_scale=getattr(args, "guidance", 1.75),
        keep_epoch_checkpoints=getattr(args, "keep_checkpoints", True),
    )


def _checkpoint_path(run_dir: Path, explicit: Path | None, filename: str) -> Path:
    return explicit if explicit is not None else run_dir / filename


def _load_vae(path: Path, device: torch.device) -> tuple[CompactVAE, VAEConfig, DataConfig]:
    state = torch.load(path, map_location=device, weights_only=True)
    config = VAEConfig.from_mapping(state["vae_config"])
    data = DataConfig.from_mapping(state["data_config"])
    model = CompactVAE(config).to(device)
    model.load_state_dict(state["model_state"])
    model.eval()
    return model, config, data


def _load_denoiser(path: Path, device: torch.device) -> tuple[CompactLatentUNet, DiffusionConfig]:
    state = torch.load(path, map_location=device, weights_only=True)
    config = DiffusionConfig.from_mapping(state["diffusion_config"])
    model = CompactLatentUNet(config).to(device)
    model.load_state_dict(state.get("ema_model_state", state["model_state"]))
    model.eval()
    return model, config


def _train_vae_stage(
    args: argparse.Namespace,
    data: DataConfig,
    device: torch.device,
    *,
    epochs: int,
) -> tuple[CompactVAE, Path, Path]:
    vae_config = _vae_config(args)
    train_config = _training_config(
        args,
        epochs=epochs,
        learning_rate=args.vae_lr,
        eval_every=args.vae_eval_every,
    )
    vae = CompactVAE(vae_config)
    checkpoint = train_vae(vae, data, train_config, vae_config, device)
    stats_path = args.run_dir / "latent_stats.json"
    compute_latent_stats(vae, data, train_config, device, stats_path)
    return vae, checkpoint, stats_path


def _run_data(args: argparse.Namespace) -> None:
    config = _data_config(args)
    download_dataset(config)
    print(f"Dataset ready: {config.root}")


def _run_vae(args: argparse.Namespace) -> None:
    data = _data_config(args)
    if not args.no_download:
        download_dataset(data)
    device = resolve_device(args.device)
    _, checkpoint, stats = _train_vae_stage(args, data, device, epochs=args.epochs)
    print(f"VAE checkpoint: {checkpoint}")
    print(f"Latent statistics: {stats}")


def _run_diffusion(args: argparse.Namespace) -> None:
    device = resolve_device(args.device)
    vae_path = _checkpoint_path(args.run_dir, args.vae_checkpoint, "best_vae.pt")
    stats_path = _checkpoint_path(args.run_dir, args.latent_stats, "latent_stats.json")
    vae, vae_config, checkpoint_data = _load_vae(vae_path, device)
    data = replace(
        checkpoint_data,
        root=str(args.data_dir),
        num_workers=args.num_workers,
        random_flip=args.random_flip,
    )
    diffusion_config = _diffusion_config(args, latent_channels=vae_config.latent_channels)
    train_config = _training_config(
        args,
        epochs=args.epochs,
        learning_rate=args.lr,
        eval_every=args.eval_every,
        sample_steps=args.steps,
    )
    denoiser = CompactLatentUNet(diffusion_config)
    checkpoint = train_diffusion(
        vae,
        denoiser,
        data,
        train_config,
        diffusion_config,
        device,
        stats_path,
        resume_checkpoint=args.resume,
    )
    print(f"Diffusion checkpoint: {checkpoint}")


def _run_train(args: argparse.Namespace) -> None:
    data = _data_config(args)
    if not args.no_download:
        download_dataset(data)
    device = resolve_device(args.device)
    vae, _, stats_path = _train_vae_stage(args, data, device, epochs=args.vae_epochs)
    diffusion_config = _diffusion_config(args, latent_channels=vae.config.latent_channels)
    train_config = _training_config(
        args,
        epochs=args.diffusion_epochs,
        learning_rate=args.lr,
        eval_every=args.eval_every,
        sample_steps=args.steps,
    )
    checkpoint = train_diffusion(
        vae,
        CompactLatentUNet(diffusion_config),
        data,
        train_config,
        diffusion_config,
        device,
        stats_path,
        resume_checkpoint=args.resume,
    )
    print(f"Training complete: {checkpoint}")


def _run_sample(args: argparse.Namespace) -> None:
    device = resolve_device(args.device)
    vae_path = _checkpoint_path(args.run_dir, args.vae_checkpoint, "best_vae.pt")
    diffusion_path = _checkpoint_path(args.run_dir, args.diffusion_checkpoint, "best_diffusion_fid.pt")
    stats_path = _checkpoint_path(args.run_dir, args.latent_stats, "latent_stats.json")
    vae, _, data = _load_vae(vae_path, device)
    denoiser, diffusion_config = _load_denoiser(diffusion_path, device)
    images = sample_images(
        vae,
        denoiser,
        diffusion_config,
        load_latent_stats(stats_path, device),
        args.num_samples,
        data.image_size,
        device,
        method=args.method,
        sample_steps=args.steps,
        guidance_scale=args.guidance,
    )
    output = args.output or args.run_dir / "samples.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    save_image_grid(images, output, nrow=args.nrow)
    print(f"Samples saved: {output}")


def _run_eval(args: argparse.Namespace) -> None:
    device = resolve_device(args.device)
    vae_path = _checkpoint_path(args.run_dir, args.vae_checkpoint, "best_vae.pt")
    diffusion_path = _checkpoint_path(args.run_dir, args.diffusion_checkpoint, "best_diffusion_fid.pt")
    stats_path = _checkpoint_path(args.run_dir, args.latent_stats, "latent_stats.json")
    vae, _, data = _load_vae(vae_path, device)
    data = replace(data, root=str(args.data_dir), num_workers=args.num_workers, random_flip=False)
    denoiser, diffusion_config = _load_denoiser(diffusion_path, device)
    evaluate_diffusion(
        vae,
        denoiser,
        diffusion_config,
        data,
        device,
        stats_path,
        args.run_dir,
        num_samples=args.num_samples,
        method=args.method,
        sample_steps=args.steps,
        guidance_scale=args.guidance,
    )


def _configure_training_parser(parser: argparse.ArgumentParser, *, full: bool) -> None:
    _add_data_args(parser)
    _add_train_runtime_args(parser)
    _add_vae_args(parser)
    _add_diffusion_args(parser)
    _add_sampling_args(parser)
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument("--vae-lr", type=float, default=1e-4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--vae-eval-every", type=int, default=10)
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--fid-samples", type=int, default=1024)
    parser.add_argument("--grid-size", type=int, default=40)
    parser.add_argument("--keep-checkpoints", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--resume", type=_path)
    if full:
        parser.add_argument("--vae-epochs", type=int, default=120)
        parser.add_argument("--diffusion-epochs", type=int, default=500)


def build_parser() -> argparse.ArgumentParser:
    """Build the public command-line parser."""

    parser = argparse.ArgumentParser(
        prog="ldm",
        description="Train and evaluate a compact class-conditioned latent diffusion model.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    data_parser = subparsers.add_parser("data", aliases=["download-data"], help="Download or prepare a dataset.")
    _add_data_args(data_parser)
    data_parser.set_defaults(handler=_run_data)

    train_parser = subparsers.add_parser("train", help="Run VAE and diffusion training end to end.")
    _configure_training_parser(train_parser, full=True)
    train_parser.set_defaults(handler=_run_train)

    vae_parser = subparsers.add_parser("vae", aliases=["train-vae"], help="Train the VAE and compute latent statistics.")
    _add_data_args(vae_parser)
    _add_train_runtime_args(vae_parser)
    _add_vae_args(vae_parser)
    vae_parser.add_argument("--epochs", type=int, default=120)
    vae_parser.add_argument("--vae-lr", type=float, default=1e-4)
    vae_parser.add_argument("--vae-eval-every", type=int, default=10)
    vae_parser.add_argument("--save-every", type=int, default=10)
    vae_parser.add_argument("--no-download", action="store_true")
    vae_parser.set_defaults(handler=_run_vae)

    diffusion_parser = subparsers.add_parser(
        "diffusion",
        aliases=["train-diffusion"],
        help="Train diffusion using an existing VAE.",
    )
    _add_data_args(diffusion_parser)
    _add_train_runtime_args(diffusion_parser)
    _add_diffusion_args(diffusion_parser)
    _add_sampling_args(diffusion_parser)
    diffusion_parser.add_argument("--epochs", type=int, default=500)
    diffusion_parser.add_argument("--lr", type=float, default=2e-4)
    diffusion_parser.add_argument("--eval-every", type=int, default=25)
    diffusion_parser.add_argument("--save-every", type=int, default=25)
    diffusion_parser.add_argument("--fid-samples", type=int, default=1024)
    diffusion_parser.add_argument("--grid-size", type=int, default=40)
    diffusion_parser.add_argument("--keep-checkpoints", action=argparse.BooleanOptionalAction, default=True)
    diffusion_parser.add_argument("--vae-checkpoint", type=_path)
    diffusion_parser.add_argument("--latent-stats", type=_path)
    diffusion_parser.add_argument("--resume", type=_path)
    diffusion_parser.set_defaults(handler=_run_diffusion)

    sample_parser = subparsers.add_parser("sample", help="Generate images from saved checkpoints.")
    _add_run_args(sample_parser)
    _add_sampling_args(sample_parser, final=True)
    sample_parser.add_argument("--num-samples", type=int, default=40)
    sample_parser.add_argument("--nrow", type=int, default=10)
    sample_parser.add_argument("--vae-checkpoint", type=_path)
    sample_parser.add_argument("--diffusion-checkpoint", type=_path)
    sample_parser.add_argument("--latent-stats", type=_path)
    sample_parser.add_argument("--output", type=_path)
    sample_parser.set_defaults(handler=_run_sample)

    eval_parser = subparsers.add_parser("eval", help="Compute FID and Inception Score.")
    _add_run_args(eval_parser)
    _add_sampling_args(eval_parser, final=True)
    eval_parser.add_argument("--data-dir", type=_path, default=Path("data"))
    eval_parser.add_argument("--num-workers", type=int, default=0)
    eval_parser.add_argument("--num-samples", type=int, default=5000)
    eval_parser.add_argument("--vae-checkpoint", type=_path)
    eval_parser.add_argument("--diffusion-checkpoint", type=_path)
    eval_parser.add_argument("--latent-stats", type=_path)
    eval_parser.set_defaults(handler=_run_eval)

    return parser


def run_cli(args: argparse.Namespace) -> None:
    """Execute a parsed command."""

    args.handler(args)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command-line interface."""

    parser = build_parser()
    run_cli(parser.parse_args(argv))
    return 0
