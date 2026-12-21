"""Optimizer builder supporting AdamW and SGD with per-model overrides."""

from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn


def build_optimizer(
    model: nn.Module,
    opt_cfg: Dict[str, Any],
    model_cfg: Dict[str, Any] | None = None,
) -> torch.optim.Optimizer:
    """Create configured optimizer using optional per-architecture LR and weight decay."""
    model_cfg = model_cfg or {}
    name = str(opt_cfg.get("name", "adamw")).lower()
    lr = float(model_cfg.get("lr", opt_cfg.get("lr", 3e-4)))
    weight_decay = float(model_cfg.get("weight_decay", opt_cfg.get("weight_decay", 1e-2)))
    params = [p for p in model.parameters() if p.requires_grad]

    if name == "adamw":
        betas = tuple(float(x) for x in opt_cfg.get("betas", [0.9, 0.999]))
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, betas=betas)
    if name == "sgd":
        momentum = float(opt_cfg.get("momentum", 0.9))
        return torch.optim.SGD(
            params, lr=lr, momentum=momentum, weight_decay=weight_decay, nesterov=True
        )
    raise ValueError(f"Unsupported optimizer '{name}'. Expected 'adamw' or 'sgd'.")
