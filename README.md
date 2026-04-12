# Compact Latent DDPM

This project implements a small latent diffusion pipeline that is trainable on a laptop GPU and structured so it can later be extended toward a more pretrained-compatible hybrid design.

## Features

- Dataclass-based configuration objects
- Type hints and docstrings throughout the code
- Compact convolutional autoencoder for latent space learning
- DDPM training in latent space with a small UNet denoiser
- `argparse` CLI for dataset download, autoencoder training, diffusion training, and sampling
- Defaults chosen to be reasonable for an RTX 4050 laptop

## Recommended workflow

1. Download and prepare a dataset:

```bash
python scripts/run.py download-data --dataset cifar10 --root ./data
```

2. Train the latent autoencoder:

```bash
python scripts/run.py train-autoencoder --dataset cifar10 --epochs 20 --batch-size 64
```

3. Train the latent DDPM:

```bash
python scripts/run.py train-diffusion --dataset cifar10 --epochs 40 --batch-size 64
```

4. Sample images:

```bash
python scripts/run.py sample --num-samples 16 --output ./outputs/samples.png
```

## Notes

- The default dataset is CIFAR-10 resized to `64x64`.
- The code intentionally keeps configuration and model components modular so we can later add a larger architecture or checkpoint conversion path.
- For best performance on NVIDIA GPUs, install a CUDA-enabled PyTorch build in your environment.
