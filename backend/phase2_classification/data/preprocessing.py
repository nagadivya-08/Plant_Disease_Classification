"""Architecture-specific preprocessing and training-only data augmentation."""

from __future__ import annotations

from typing import Any, Dict, Tuple

from torchvision import transforms


def build_transforms(
    model_cfg: Dict[str, Any],
    aug_cfg: Dict[str, Any] | None = None,
    is_train: bool = True,
) -> transforms.Compose:
    """Build deterministic eval transforms or augmented train-only transforms.

    Args:
        model_cfg: Per-architecture dictionary from `training_config.yaml`
            containing `image_size`, `resize_size`, `mean`, and `std`.
        aug_cfg: Augmentation configuration section (used only if `is_train=True`).
        is_train: True for training transforms, False for validation/test/external eval.
    """
    image_size = int(model_cfg["image_size"])
    resize_size = int(model_cfg.get("resize_size", int(round(image_size * 1.14))))
    mean = tuple(float(x) for x in model_cfg.get("mean", [0.485, 0.456, 0.406]))
    std = tuple(float(x) for x in model_cfg.get("std", [0.229, 0.224, 0.225]))

    if not is_train:
        return transforms.Compose([
            transforms.Resize(resize_size),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])

    aug_cfg = aug_cfg or {}
    scale = tuple(float(x) for x in aug_cfg.get("random_resized_crop_scale", [0.7, 1.0]))
    ops = [transforms.RandomResizedCrop(image_size, scale=scale)]

    if aug_cfg.get("random_horizontal_flip", True):
        ops.append(transforms.RandomHorizontalFlip(p=0.5))
    if aug_cfg.get("random_vertical_flip", True):
        ops.append(transforms.RandomVerticalFlip(p=0.5))

    rot_deg = float(aug_cfg.get("random_rotation_deg", 0.0))
    if rot_deg > 0:
        ops.append(transforms.RandomRotation(degrees=rot_deg))

    cj = aug_cfg.get("color_jitter", None)
    if cj:
        ops.append(
            transforms.ColorJitter(
                brightness=float(cj.get("brightness", 0.0)),
                contrast=float(cj.get("contrast", 0.0)),
                saturation=float(cj.get("saturation", 0.0)),
                hue=float(cj.get("hue", 0.0)),
            )
        )

    ops.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    re_p = float(aug_cfg.get("random_erasing_p", 0.0))
    if re_p > 0:
        ops.append(transforms.RandomErasing(p=re_p, scale=(0.02, 0.15)))

    return transforms.Compose(ops)


def get_normalization_stats(model_cfg: Dict[str, Any]) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
    """Return (mean, std) normalization tuples for a given architecture config."""
    mean = tuple(float(x) for x in model_cfg.get("mean", [0.485, 0.456, 0.406]))
    std = tuple(float(x) for x in model_cfg.get("std", [0.229, 0.224, 0.225]))
    return mean, std
