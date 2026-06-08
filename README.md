# Compact CIFAR-10 Latent Diffusion

A small, typed PyTorch implementation of class-conditioned latent diffusion for
CIFAR-10. The default configuration is the strongest completed experiment from
this project:

- KL-VAE with an `8 x 8 x 8` latent tensor
- attention at the first latent UNet level and bottleneck
- cosine diffusion schedule with 1,000 timesteps
- CIFAR-10 class conditioning and classifier-free guidance
- mixed precision, gradient accumulation, EMA, DDIM, FID, and Inception Score

The code is designed to remain understandable and train on a 6 GB RTX 4050.
Datasets, checkpoints, outputs, and report artifacts are intentionally excluded
from Git.

## Install

Python 3.10 or newer is required. Install PyTorch for your CUDA version first,
then install the project:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e .[dev]
```

The installed command is `ldm`. From a source checkout, every command also works
as `python scripts/run.py ...` or `python -m latent_ddpm ...`.

## Train

Run the complete recommended pipeline:

```bash
ldm train
```

This downloads CIFAR-10, trains the VAE, computes latent statistics, and trains
the class-conditioned diffusion model. Files are written to `runs/cifar10/`.

The defaults use physical batch size 64 with gradient accumulation 2. If memory
is tight:

```bash
ldm train --batch-size 32 --grad-accum 4
```

Run stages separately when reusing an existing VAE:

```bash
ldm data
ldm vae
ldm diffusion
```

Useful training overrides are available through:

```bash
ldm train --help
ldm diffusion --help
```

## Sample

Sampling reads architecture settings directly from checkpoint metadata:

```bash
ldm sample
```

The default command loads checkpoints from `runs/cifar10/`, generates 40
class-balanced images with DDIM-250 and guidance scale 1.75, and writes
`runs/cifar10/samples.png`.

Use another run directory without repeating model parameters:

```bash
ldm sample --run-dir runs/experiment-2 --steps 500
```

## Evaluate

Run the final 5,000-sample evaluation:

```bash
ldm eval
```

This saves FID, Inception Score, and a sample grid under
`runs/cifar10/metrics/`.

## Project Layout

```text
src/latent_ddpm/
  cli.py          command-line interface
  config.py       validated dataclasses and CIFAR-10 preset
  datasets.py     datasets and transforms
  diffusion.py    DDPM/DDIM scheduler
  metrics.py      metrics and training curves
  models.py       VAE, attention, and latent UNet
  trainer.py      training, sampling, and evaluation
  utils.py        device, JSON, checkpoint, and image helpers
scripts/run.py    source-checkout entry point
tests/            fast configuration and shape tests
```

## Development

Run the checks:

```bash
python scripts/check_repo.py
python -m compileall src scripts tests
python -m unittest discover -s tests
pytest
ruff check src scripts tests
```

## GitHub Safety

`.gitignore` excludes all local datasets, `outputs*`, `runs/`, checkpoints,
metrics, generated reports, LaTeX artifacts, virtual environments, and caches.
New training results will therefore not be added by `git add .`.

Some generated artifacts were tracked in the repository before the ignore rules
were added. `.gitignore` cannot retroactively untrack them. To remove them only
from the Git index while keeping every local file, review `git status`, then run:

```bash
git rm -r --cached .
git add .
git status
```

The first command does not delete working-tree files; it rebuilds the index.
Only commit after confirming that `git status` contains source, tests,
`README.md`, `pyproject.toml`, and `.gitignore`, but no outputs or checkpoints.
`python scripts/check_repo.py` performs the same tracked-file audit and exits
with an error until the index is clean.

See `PRUNE_CANDIDATES.md` for optional local cleanup. Nothing in that list is
deleted automatically.
