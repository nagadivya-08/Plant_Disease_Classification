"""ResNet50 classifier builder (torchvision, 155-class head)."""

from __future__ import annotations

import torch.nn as nn
from torchvision import models


def build_resnet50(
    num_classes: int = 155,
    pretrained: bool = True,
    dropout: float = 0.2,
    weights_name: str = "IMAGENET1K_V2",
) -> nn.Module:
    """Create a ResNet50 backbone with a configurable dropout + linear head.

    Note: Pretrained weights are downloaded only at execution time on Kaggle
    (never during local code generation).
    """
    weights = getattr(models.ResNet50_Weights, weights_name) if pretrained else None
    model = models.resnet50(weights=weights)
    in_features = model.fc.in_features
    if dropout > 0:
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
    else:
        model.fc = nn.Linear(in_features, num_classes)
    return model
