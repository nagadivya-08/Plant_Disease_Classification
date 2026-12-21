"""Learning-rate scheduler builders (cosine warmup, cosine, plateau, step)."""

from __future__ import annotations

import math
from typing import Any, Dict, Optional

import torch
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR, ReduceLROnPlateau, StepLR


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    sched_cfg: Dict[str, Any],
    epochs: int,
) -> Optional[Any]:
    """Create epoch-level LR scheduler."""
    name = str(sched_cfg.get("name", "cosine_warmup")).lower()
    min_lr = float(sched_cfg.get("min_lr", 1e-6))

    if name == "none":
        return None

    if name == "cosine_warmup":
        warmup_epochs = max(0, int(sched_cfg.get("warmup_epochs", 2)))
        base_lrs = [pg["lr"] for pg in optimizer.param_groups]
        min_ratio = min_lr / max(max(base_lrs), 1e-12)

        def lr_lambda(epoch: int) -> float:
            if warmup_epochs > 0 and epoch < warmup_epochs:
                return float(epoch + 1) / float(warmup_epochs)
            denom = max(epochs - warmup_epochs, 1)
            progress = min(max(epoch - warmup_epochs, 0) / float(denom), 1.0)
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_ratio + (1.0 - min_ratio) * cosine

        return LambdaLR(optimizer, lr_lambda=lr_lambda)

    if name == "cosine":
        return CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=min_lr)

    if name == "plateau":
        return ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=float(sched_cfg.get("plateau_factor", 0.5)),
            patience=int(sched_cfg.get("plateau_patience", 2)),
            min_lr=min_lr,
        )

    if name == "step":
        return StepLR(
            optimizer,
            step_size=int(sched_cfg.get("step_size", 7)),
            gamma=float(sched_cfg.get("step_gamma", 0.1)),
        )

    raise ValueError(
        f"Unsupported scheduler '{name}'. "
        "Expected one of ('cosine_warmup', 'cosine', 'plateau', 'step', 'none')."
    )
