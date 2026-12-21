"""ConvNeXt-Tiny classifier builder (torchvision, 155-class head)."""

from __future__ import annotations

import torch.nn as nn
from torchvision import models


def build_convnext_tiny(
    num_classes: int = 155,
    pretrained: bool = True,
    dropout: float = 0.0,
    weights_name: str = "IMAGENET1K_V1",
) -> nn.Module:
    """Create a ConvNeXt-Tiny backbone preserving LayerNorm2d + Flatten head structure."""
    weights = getattr(models.ConvNeXt_Tiny_Weights, weights_name) if pretrained else None
    model = models.convnext_tiny(weights=weights)
    in_features = model.classifier[2].in_features
    if dropout > 0:
        model.classifier = nn.Sequential(
            model.classifier[0],  # LayerNorm2d
            model.classifier[1],  # Flatten
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
    else:
        model.classifier[2] = nn.Linear(in_features, num_classes)
    return model
