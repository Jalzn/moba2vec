"""Deterministic seeding utilities for CPU and NVIDIA H100 reproducibility."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def seed_everything(seed: int, *, deterministic_algorithms: bool = True) -> None:
    """Seed Python, NumPy, and PyTorch RNGs and configure deterministic kernels."""
    if seed < 0:
        raise ValueError(f"Seed must be non-negative, got {seed}")

    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic_algorithms:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = deterministic_algorithms
    torch.backends.cudnn.benchmark = not deterministic_algorithms
    torch.use_deterministic_algorithms(deterministic_algorithms, warn_only=False)


def worker_init_fn(worker_id: int) -> None:
    """Seed NumPy and Python RNGs deterministically inside DataLoader workers."""
    worker_seed = int(torch.initial_seed() % (2**32))
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    _ = worker_id
