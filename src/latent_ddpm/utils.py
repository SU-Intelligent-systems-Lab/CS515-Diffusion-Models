"""Utility helpers for device selection, checkpoints, and visualization."""

from __future__ import annotations

import json
import random
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torchvision.utils import make_grid


def set_seed(seed: int) -> None:
    """Set random seeds for reproducible experiments."""

    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve the training device with a safe CUDA fallback."""

    if requested not in {"auto", "cpu", "cuda"}:
        raise ValueError(f"Unsupported device: {requested}")
    if requested in {"auto", "cuda"} and torch.cuda.is_available():
        return torch.device("cuda")
    if requested == "cuda":
        print("CUDA was requested but is unavailable; falling back to CPU")
    return torch.device("cpu")


def save_checkpoint(payload: Mapping[str, Any], path: Path) -> None:
    """Serialize a PyTorch checkpoint to disk."""

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def save_json(payload: Mapping[str, Any], path: Path) -> None:
    """Write a small JSON metadata file."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def save_image_grid(tensor: torch.Tensor, path: Path, nrow: int = 4) -> None:
    """Save a normalized image tensor grid to an image file."""

    grid = make_grid(tensor.clamp(-1, 1), nrow=nrow)
    grid = ((grid + 1.0) * 127.5).to(torch.uint8).permute(1, 2, 0).cpu().numpy()
    Image.fromarray(grid).save(path)
