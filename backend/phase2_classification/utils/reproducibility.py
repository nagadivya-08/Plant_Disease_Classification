"""Reproducibility utilities: deterministic seeding across Python, NumPy, and PyTorch."""

from __future__ import annotations

import os
import random
from typing import Optional

import numpy as np
import torch


def set_global_seed(
    seed: int = 42,
    deterministic: bool = True,
    cudnn_benchmark: bool = False,
) -> None:
    """Set random seeds and deterministic flags across all relevant libraries."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = bool(deterministic)
    torch.backends.cudnn.benchmark = bool(cudnn_benchmark)

    if deterministic:
        # Warn-only avoids crashing on occasional non-deterministic CUDA scatter ops
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass


def seed_worker(worker_id: int) -> None:
    """DataLoader worker_init_fn ensuring distinct deterministic seeds per worker."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_torch_generator(seed: int = 42) -> torch.Generator:
    """Create a seeded PyTorch generator for DataLoader shuffling/sampling."""
    gen = torch.Generator()
    gen.manual_seed(seed)
    return gen


def get_device(prefer_cuda: bool = True) -> torch.device:
    """Return CUDA device when available and requested, otherwise CPU."""
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def get_environment_info(seed: Optional[int] = None) -> dict:
    """Capture runtime hardware/software metadata for experiment provenance."""
    info = {
        "python_seed": seed,
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda if torch.cuda.is_available() else None,
        "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu_vram_gb"] = round(props.total_memory / (1024**3), 2)
    return info
