"""DataLoader builders with deterministic worker seeding and optional WeightedRandomSampler."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from ..utils.reproducibility import make_torch_generator, seed_worker
from .dataset import (
    AgriFoundationDataset,
    build_class_mapping,
    clear_corrupt_worker_logs,
    compute_class_counts,
    safe_collate_fn,
)
from .preprocessing import build_transforms


def _build_weighted_sampler(
    dataset: AgriFoundationDataset,
    class_counts: List[int],
    max_weight: float = 10.0,
    seed: int = 42,
) -> WeightedRandomSampler:
    """Create a sqrt-inverse weighted sampler capped to prevent overfitting n=1..5 classes."""
    class_w = []
    for c in class_counts:
        if c <= 0:
            class_w.append(0.0)
        else:
            class_w.append(1.0 / (float(c) ** 0.5))
    nonzero = [w for w in class_w if w > 0]
    mean_w = sum(nonzero) / max(len(nonzero), 1)
    class_w = [min(w / mean_w, max_weight) if w > 0 else 0.0 for w in class_w]

    sample_weights = [class_w[s["label_idx"]] for s in dataset.samples]
    gen = make_torch_generator(seed)
    return WeightedRandomSampler(
        weights=torch.tensor(sample_weights, dtype=torch.double),
        num_samples=len(sample_weights),
        replacement=True,
        generator=gen,
    )


def build_train_val_loaders(
    cfg: Dict[str, Any],
    model_name: str,
    class_mapping_save_path: Path | None = None,
    train_corrupt_log_path: Path | None = None,
    val_corrupt_log_path: Path | None = None,
    clear_corrupt_logs: bool = True,
) -> Tuple[DataLoader, DataLoader, Dict[str, int], List[int]]:
    """Build train and validation DataLoaders using frozen Phase 1.5 manifests."""
    paths_cfg = cfg["paths"]
    data_cfg = cfg["data"]
    train_cfg = cfg["training"]
    eval_cfg = cfg["evaluation"]
    exp_cfg = cfg["experiment"]
    model_cfg = cfg["models"][model_name]

    data_root = Path(paths_cfg["data_root"])
    manifest_dir = Path(paths_cfg["manifest_dir"])
    train_csv = manifest_dir / paths_cfg["train_manifest"]
    val_csv = manifest_dir / paths_cfg["val_manifest"]

    class_to_idx, _ = build_class_mapping(train_csv, save_path=class_mapping_save_path)
    expected_classes = int(exp_cfg.get("num_classes", len(class_to_idx)))
    if len(class_to_idx) != expected_classes:
        raise ValueError(
            f"Expected {expected_classes} classes in {train_csv.name}, found {len(class_to_idx)}."
        )

    train_tf = build_transforms(model_cfg, aug_cfg=data_cfg.get("augmentation"), is_train=True)
    eval_tf = build_transforms(model_cfg, aug_cfg=None, is_train=False)

    verify_paths = bool(paths_cfg.get("verify_paths_on_startup", True))
    max_missing_ratio = float(paths_cfg.get("max_missing_ratio_allowed", 0.0))
    corrupt_policy = str(data_cfg.get("corrupt_image_policy", "skip_and_log"))

    if clear_corrupt_logs:
        clear_corrupt_worker_logs(train_corrupt_log_path)
        clear_corrupt_worker_logs(val_corrupt_log_path)

    train_ds = AgriFoundationDataset(
        manifest_path=train_csv,
        data_root=data_root,
        class_to_idx=class_to_idx,
        transform=train_tf,
        corrupt_image_policy=corrupt_policy,
        unknown_class_policy="raise",
        verify_paths=verify_paths,
        max_missing_ratio=max_missing_ratio,
        corrupt_log_path=train_corrupt_log_path,
    )
    val_ds = AgriFoundationDataset(
        manifest_path=val_csv,
        data_root=data_root,
        class_to_idx=class_to_idx,
        transform=eval_tf,
        corrupt_image_policy=corrupt_policy,
        unknown_class_policy="raise",
        verify_paths=verify_paths,
        max_missing_ratio=max_missing_ratio,
        corrupt_log_path=val_corrupt_log_path,
    )

    # Assert strict duplicate-group isolation before creating loaders
    overlap_groups = train_ds.duplicate_group_ids & val_ds.duplicate_group_ids
    if overlap_groups:
        raise RuntimeError(
            f"Duplicate-group leakage detected between train and val: {len(overlap_groups)} overlapping IDs."
        )

    class_counts = compute_class_counts(train_csv, class_to_idx)
    num_workers = int(data_cfg.get("num_workers", 2))
    pin_memory = bool(data_cfg.get("pin_memory", True)) and torch.cuda.is_available()
    persistent = bool(data_cfg.get("persistent_workers", True)) and num_workers > 0
    prefetch = int(data_cfg.get("prefetch_factor", 2)) if num_workers > 0 else None

    train_bs = int(model_cfg.get("batch_size", train_cfg.get("batch_size", 32)))
    eval_bs = int(eval_cfg.get("batch_size", 64))
    seed = int(exp_cfg.get("seed", 42))

    use_sampler = bool(data_cfg.get("use_weighted_sampler", False))
    sampler = None
    if use_sampler:
        max_w = float(cfg.get("loss", {}).get("max_class_weight", 10.0))
        sampler = _build_weighted_sampler(train_ds, class_counts, max_weight=max_w, seed=seed)

    loader_kwargs: Dict[str, Any] = {
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "worker_init_fn": seed_worker,
        "collate_fn": safe_collate_fn,
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = persistent
        loader_kwargs["prefetch_factor"] = prefetch

    train_loader = DataLoader(
        train_ds,
        batch_size=train_bs,
        shuffle=(sampler is None),
        sampler=sampler,
        drop_last=False,
        generator=(make_torch_generator(seed) if sampler is None else None),
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=eval_bs,
        shuffle=False,
        drop_last=False,
        **loader_kwargs,
    )
    return train_loader, val_loader, class_to_idx, class_counts


def build_eval_loader(
    cfg: Dict[str, Any],
    model_name: str,
    manifest_path: Path,
    class_to_idx: Dict[str, int],
    unknown_class_policy: str = "raise",
    return_meta: bool = False,
    corrupt_log_path: Path | None = None,
) -> Tuple[DataLoader, AgriFoundationDataset]:
    """Build a deterministic DataLoader for validation, internal test, or external PlantDoc."""
    paths_cfg = cfg["paths"]
    data_cfg = cfg["data"]
    eval_cfg = cfg["evaluation"]
    model_cfg = cfg["models"][model_name]

    clear_corrupt_worker_logs(corrupt_log_path)
    eval_tf = build_transforms(model_cfg, aug_cfg=None, is_train=False)
    ds = AgriFoundationDataset(
        manifest_path=manifest_path,
        data_root=Path(paths_cfg["data_root"]),
        class_to_idx=class_to_idx,
        transform=eval_tf,
        corrupt_image_policy=str(data_cfg.get("corrupt_image_policy", "skip_and_log")),
        unknown_class_policy=unknown_class_policy,
        verify_paths=bool(paths_cfg.get("verify_paths_on_startup", True)),
        max_missing_ratio=float(paths_cfg.get("max_missing_ratio_allowed", 0.0)),
        return_meta=return_meta,
        corrupt_log_path=corrupt_log_path,
    )

    num_workers = int(data_cfg.get("num_workers", 2))
    pin_memory = bool(data_cfg.get("pin_memory", True)) and torch.cuda.is_available()
    loader_kwargs: Dict[str, Any] = {
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "worker_init_fn": seed_worker,
        "collate_fn": safe_collate_fn,
    }
    if num_workers > 0:
        loader_kwargs["prefetch_factor"] = int(data_cfg.get("prefetch_factor", 2))

    loader = DataLoader(
        ds,
        batch_size=int(eval_cfg.get("batch_size", 64)),
        shuffle=False,
        drop_last=False,
        **loader_kwargs,
    )
    return loader, ds
