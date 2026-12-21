"""ViT-S/16 classifier builder (timm `vit_small_patch16_224`, 155-class head)."""

from __future__ import annotations

import torch.nn as nn


def build_vit_s16(
    num_classes: int = 155,
    pretrained: bool = True,
    dropout: float = 0.1,
    timm_model_name: str = "vit_small_patch16_224",
) -> nn.Module:
    """Create a ViT-S/16 backbone via `timm`.

    Rationale: `torchvision` provides `vit_b_16` / `vit_l_16` but does not ship
    `vit_s_16`. `timm`'s `vit_small_patch16_224` is the standard PyTorch implementation.
    """
    try:
        import timm
    except ImportError as exc:
        raise ImportError(
            "`timm` is required for ViT-S/16. Install via: pip install timm>=0.9.16"
        ) from exc

    model = timm.create_model(
        timm_model_name,
        pretrained=pretrained,
        num_classes=num_classes,
        drop_rate=dropout,
    )
    return model
