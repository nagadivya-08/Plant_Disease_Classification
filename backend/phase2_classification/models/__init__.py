"""Model factory registry for Phase 2 classification architectures."""

from __future__ import annotations

from typing import Any, Dict

import torch.nn as nn

from .convnext_tiny import build_convnext_tiny
from .efficientnetv2_s import build_efficientnetv2_s
from .resnet50 import build_resnet50
from .vit_s16 import build_vit_s16

SUPPORTED_MODELS = ("resnet50", "efficientnetv2_s", "convnext_tiny", "vit_s16")


def build_model(
    model_name: str,
    num_classes: int = 155,
    model_cfg: Dict[str, Any] | None = None,
    pretrained: bool | None = None,
) -> nn.Module:
    """Instantiate one of the four supported classification backbones."""
    model_cfg = model_cfg or {}
    use_pretrained = bool(model_cfg.get("pretrained", True)) if pretrained is None else bool(pretrained)
    dropout = float(model_cfg.get("dropout", 0.0))

    if model_name == "resnet50":
        return build_resnet50(
            num_classes=num_classes,
            pretrained=use_pretrained,
            dropout=dropout,
            weights_name=str(model_cfg.get("weights_name", "IMAGENET1K_V2")),
        )
    if model_name == "efficientnetv2_s":
        return build_efficientnetv2_s(
            num_classes=num_classes,
            pretrained=use_pretrained,
            dropout=dropout,
            weights_name=str(model_cfg.get("weights_name", "IMAGENET1K_V1")),
        )
    if model_name == "convnext_tiny":
        return build_convnext_tiny(
            num_classes=num_classes,
            pretrained=use_pretrained,
            dropout=dropout,
            weights_name=str(model_cfg.get("weights_name", "IMAGENET1K_V1")),
        )
    if model_name == "vit_s16":
        return build_vit_s16(
            num_classes=num_classes,
            pretrained=use_pretrained,
            dropout=dropout,
            timm_model_name=str(model_cfg.get("timm_model_name", "vit_small_patch16_224")),
        )
    raise ValueError(f"Unsupported model '{model_name}'. Expected one of {SUPPORTED_MODELS}.")
