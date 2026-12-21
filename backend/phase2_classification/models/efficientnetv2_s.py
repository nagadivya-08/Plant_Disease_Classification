"""EfficientNetV2-S classifier builder (torchvision, 155-class head)."""

from __future__ import annotations

import torch.nn as nn
from torchvision import models


def build_efficientnetv2_s(
    num_classes: int = 155,
    pretrained: bool = True,
    dropout: float = 0.3,
    weights_name: str = "IMAGENET1K_V1",
) -> nn.Module:
    """Create an EfficientNetV2-S backbone with a 155-class classification head.

    Note: `torchvision` EfficientNetV2-S classifier is `Sequential(Dropout, Linear)`.
    """
    weights = getattr(models.EfficientNet_V2_S_Weights, weights_name) if pretrained else None
    model = models.efficientnet_v2_s(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout, inplace=True),
        nn.Linear(in_features, num_classes),
    )
    return model
