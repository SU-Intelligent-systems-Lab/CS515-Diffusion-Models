# Compact Latent DDPM

A latent diffusion pipeline (DDPM in latent space) targeting CIFAR-10 on a laptop GPU (RTX 4050 or equivalent). A compact convolutional autoencoder first learns a 4×8×8 latent space; a UNet denoiser then learns to reverse a DDPM noise process in that space.

## Features

- Dataclass-based typed configuration
- Compact convolutional autoencoder (3 × stride-2 downsample → 4-channel latent)
- DDPM UNet denoiser with sinusoidal timestep embeddings and residual blocks
- Linear beta noise schedule (Ho et al. 2020)
- `argparse` CLI for all stages: download, train, sample
- Mixed-precision training (fp16) with gradient clipping and cosine LR schedule
- Evaluation metrics tracked throughout training:
  - MSE loss curves (autoencoder + diffusion)
  - PSNR / SSIM (autoencoder reconstruction quality)
  - FID — Fréchet Inception Distance (Heusel et al. 2017)
  - Inception Score — IS mean ± std (Salimans et al. 2016)
  - FLOPs + parameter counts logged at training start
- EMA (exponential moving average) weights for sampling
- Resumable diffusion training via `--resume-checkpoint`
- Periodic sample grids saved during diffusion training
- All metrics and plots written to `outputs/`

## Requirements

- Python ≥ 3.10
- PyTorch ≥ 2.2 with CUDA
- See `pyproject.toml` for full dependency list

## Installation

```bash
pip install -e .
```

## Usage

### Step 1 — Download dataset

```bash
python scripts/run.py download-data --dataset cifar10 --root ./data
```

### Step 2 — Train the autoencoder

```bash
python scripts/run.py train-autoencoder \
  --dataset cifar10 \
  --root ./data \
  --image-size 32 \
  --batch-size 128 \
  --epochs 60 \
  --lr 2e-4 \
  --ae-base-channels 64 \
  --val-split 0.1 \
  --output-dir ./outputs
```

Saved artefacts:
- `outputs/best_autoencoder.pt` — best checkpoint by validation MSE
- `outputs/best_autoencoder_ssim.pt` — best checkpoint by validation SSIM
- `outputs/autoencoder.pt` — latest periodic checkpoint
- `outputs/autoencoder_preview_epoch_N.png` — reconstruction grids
- `outputs/curves/autoencoder_loss.png` — train + val MSE on same axes
- `outputs/curves/autoencoder_psnr.png` — train + val PSNR over epochs
- `outputs/curves/autoencoder_ssim.png` — train + val SSIM over epochs
- `outputs/metrics/autoencoder_metrics.json` — loss, PSNR, SSIM, val, and test history

### Step 3 — Train the diffusion model

```bash
python scripts/run.py train-diffusion \
  --dataset cifar10 \
  --root ./data \
  --image-size 32 \
  --batch-size 128 \
  --epochs 200 \
  --lr 2e-4 \
  --unet-base-channels 128 \
  --timesteps 1000 \
  --ae-base-channels 64 \
  --val-split 0.1 \
  --ema-decay 0.999 \
  --min-lr 2e-5 \
  --autoencoder-checkpoint ./outputs/best_autoencoder.pt \
  --output-dir ./outputs
```

To resume an interrupted run, add `--resume-checkpoint ./outputs/diffusion.pt`.

Saved artefacts:
- `outputs/best_diffusion_val.pt` — best checkpoint by validation noise-pred MSE
- `outputs/best_diffusion_fid.pt` — best checkpoint by FID during training
- `outputs/diffusion.pt` — latest periodic checkpoint (raw + EMA weights + optimizer state)
- `outputs/samples/diffusion_epoch_NNNN.png` — sample grids every 5 epochs
- `outputs/curves/diffusion_loss.png` — train + val noise-prediction MSE on same axes
- `outputs/curves/fid_curve.png` — FID over epochs
- `outputs/curves/inception_score_curve.png` — IS ± std over epochs
- `outputs/metrics/model_stats.json` — parameter counts and FLOPs
- `outputs/metrics/diffusion_metrics.json` — loss, val loss, FID, IS, best val epoch

### Step 4 — Sample images

```bash
python scripts/run.py sample \
  --ae-base-channels 64 \
  --unet-base-channels 128 \
  --timesteps 1000 \
  --num-samples 16 \
  --autoencoder-checkpoint ./outputs/best_autoencoder.pt \
  --diffusion-checkpoint ./outputs/best_diffusion_fid.pt \
  --output ./outputs/samples.png
```

## Output directory layout

```
outputs/
├── best_autoencoder.pt              ← best by val MSE
├── best_autoencoder_ssim.pt         ← best by val SSIM
├── autoencoder.pt                   ← latest periodic checkpoint
├── best_diffusion_val.pt            ← best by val noise-pred MSE
├── best_diffusion_fid.pt            ← best by FID
├── diffusion.pt                     ← latest periodic checkpoint (resumable)
├── autoencoder_preview_epoch_N.png
├── autoencoder_config.json
├── diffusion_config.json
├── samples/
│   └── diffusion_epoch_NNNN.png
├── curves/
│   ├── autoencoder_loss.png         ← train + val MSE on same axes
│   ├── autoencoder_psnr.png         ← train + val PSNR
│   ├── autoencoder_ssim.png         ← train + val SSIM
│   ├── diffusion_loss.png           ← train + val noise-pred MSE
│   ├── fid_curve.png
│   └── inception_score_curve.png
└── metrics/
    ├── model_stats.json             ← parameter counts and FLOPs
    ├── autoencoder_metrics.json     ← val/test MSE, PSNR, SSIM history
    └── diffusion_metrics.json       ← val loss, FID, IS, best val epoch
```

## Dataset options

| Flag | Dataset |
|------|---------|
| `--dataset cifar10` | CIFAR-10 (default, auto-downloaded) |
| `--dataset fashion_mnist` | FashionMNIST (auto-downloaded) |
| `--dataset imagefolder` | Custom folder — set `--image-folder-train` and `--image-folder-eval` |

## Notes

- Images are resized to the value of `--image-size` and normalised to \[-1, 1\].
- For CIFAR-10, `--image-size 32` is recommended since source images are 32×32.
- The autoencoder downsamples 8× (3 stride-2 convolutions), producing 4×4×4 latents at 32×32 or 4×8×8 at 64×64.
- FID and IS are evaluated every 20 epochs using 1,024 generated vs. real images. For publication-quality numbers, re-run `sample` with a larger `--num-samples` and compute FID externally against the full test set.
- Prefer `best_diffusion_fid.pt` over `diffusion.pt` for sampling — it tracks the best EMA checkpoint by FID rather than just the latest epoch.
- On Windows with Python 3.14, `num_workers=2` (default) works correctly. If DataLoader pickling errors appear, add `--num-workers 0` to any command.
- For CIFAR-10, `60` autoencoder epochs and `150–250` diffusion epochs are a reasonable starting range.
