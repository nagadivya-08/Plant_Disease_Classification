"""Loss functions with justified class-imbalance weighting for 155 Agri-Foundation classes."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


def compute_class_weights(
    class_counts: List[int],
    mode: str = "sqrt_inverse",
    beta: float = 0.9999,
    max_weight: float = 10.0,
) -> Optional[torch.Tensor]:
    """Compute normalized per-class weights from training frequencies.

    Supported modes:
      - `none`: unweighted standard cross-entropy.
      - `sqrt_inverse`: `1 / sqrt(n)`, normalized to mean 1.0 and capped at `max_weight`.
        Recommended default for Agri-Foundation-145k (avoids extreme gradient spikes on
        classes with n=1..5 training samples while boosting minority recall).
      - `inverse`: `1 / n`, normalized and capped at `max_weight`.
      - `effective_num`: Cui et al. (2019), `(1 - beta) / (1 - beta^n)`, normalized and capped.
    """
    if mode == "none":
        return None

    counts = np.asarray(class_counts, dtype=np.float64)
    weights = np.zeros_like(counts)
    nonzero = counts > 0

    if mode == "sqrt_inverse":
        weights[nonzero] = 1.0 / np.sqrt(counts[nonzero])
    elif mode == "inverse":
        weights[nonzero] = 1.0 / counts[nonzero]
    elif mode == "effective_num":
        weights[nonzero] = (1.0 - beta) / np.maximum(1.0 - np.power(beta, counts[nonzero]), 1e-12)
    else:
        raise ValueError(
            f"Unsupported class_weight_mode '{mode}'. "
            "Expected one of ('none', 'sqrt_inverse', 'inverse', 'effective_num')."
        )

    if nonzero.any():
        mean_w = weights[nonzero].mean()
        if mean_w > 0:
            weights[nonzero] = weights[nonzero] / mean_w
        if max_weight is not None and max_weight > 0:
            weights[nonzero] = np.minimum(weights[nonzero], float(max_weight))

    return torch.tensor(weights, dtype=torch.float32)


def build_criterion(
    loss_cfg: Dict[str, Any],
    class_counts: List[int],
    device: torch.device,
) -> Tuple[nn.Module, Optional[torch.Tensor]]:
    """Create CrossEntropyLoss configured with label smoothing and optional class weights."""
    mode = str(loss_cfg.get("class_weight_mode", "sqrt_inverse"))
    beta = float(loss_cfg.get("effective_num_beta", 0.9999))
    max_w = float(loss_cfg.get("max_class_weight", 10.0))
    label_smoothing = float(loss_cfg.get("label_smoothing", 0.0))

    weights = compute_class_weights(class_counts, mode=mode, beta=beta, max_weight=max_w)
    if weights is not None:
        weights = weights.to(device)

    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=label_smoothing)
    return criterion, weights
