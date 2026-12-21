"""CLI training entry point for Phase 2 Agri-Foundation-145k classification models.

CODE GENERATION ONLY — DO NOT EXECUTE LOCALLY.
Run on Kaggle GPU Notebooks after attaching the dataset and frozen Phase 1.5 manifests.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any, Dict, List

import yaml

from .data.dataloader import build_train_val_loaders
from .models import SUPPORTED_MODELS, build_model
from .training.losses import build_criterion
from .training.optimizer import build_optimizer
from .training.scheduler import build_scheduler
from .training.trainer import Trainer
from .utils.logging import ensure_output_structure, setup_logger
from .utils.reproducibility import get_device, get_environment_info, set_global_seed


def train_single_model(
    cfg: Dict[str, Any],
    model_name: str,
    resume: bool = False,
) -> Dict[str, Any]:
    """Train a single architecture independently using identical frozen manifests & seed."""
    exp_cfg = cfg["experiment"]
    seed = int(exp_cfg.get("seed", 42))
    set_global_seed(
        seed=seed,
        deterministic=bool(exp_cfg.get("deterministic", True)),
        cudnn_benchmark=bool(exp_cfg.get("cudnn_benchmark", False)),
    )

    dirs = ensure_output_structure(cfg["paths"]["output_dir"])
    logger = setup_logger(f"train_{model_name}", dirs["logs"] / f"train_{model_name}.log")

    device = get_device(prefer_cuda=True)
    env_info = get_environment_info(seed=seed)
    logger.info("Environment info: %s", json.dumps(env_info))

    # Persist exact resolved configuration for provenance
    cfg_snapshot = copy.deepcopy(cfg)
    cfg_snapshot["resolved_model"] = model_name
    cfg_snapshot["environment"] = env_info
    (dirs["configurations"] / f"{model_name}_resolved_config.json").write_text(
        json.dumps(cfg_snapshot, indent=2), encoding="utf-8"
    )

    class_map_path = dirs["configurations"] / "class_to_idx.json"
    train_corrupt_log = dirs["logs"] / f"{model_name}_train_corrupt_workers.jsonl"
    val_corrupt_log = dirs["logs"] / f"{model_name}_val_corrupt_workers.jsonl"
    train_loader, val_loader, class_to_idx, class_counts = build_train_val_loaders(
        cfg=cfg,
        model_name=model_name,
        class_mapping_save_path=class_map_path,
        train_corrupt_log_path=train_corrupt_log,
        val_corrupt_log_path=val_corrupt_log,
        clear_corrupt_logs=(not resume),
    )
    logger.info(
        "Loaded splits for %s | train=%d | val=%d | classes=%d | min_cls=%d | max_cls=%d",
        model_name, len(train_loader.dataset), len(val_loader.dataset),
        len(class_to_idx), min(class_counts), max(class_counts),
    )

    model_cfg = cfg["models"][model_name]
    model = build_model(model_name, num_classes=len(class_to_idx), model_cfg=model_cfg)
    criterion, class_weights = build_criterion(cfg["loss"], class_counts, device=device)
    if class_weights is not None:
        logger.info(
            "Loss class weights (%s): min=%.3f | median=%.3f | max=%.3f",
            cfg["loss"].get("class_weight_mode"),
            float(class_weights.min().item()),
            float(class_weights.median().item()),
            float(class_weights.max().item()),
        )

    optimizer = build_optimizer(model, cfg["optimizer"], model_cfg=model_cfg)
    scheduler = build_scheduler(optimizer, cfg["scheduler"], epochs=int(cfg["training"]["epochs"]))

    trainer = Trainer(
        model=model,
        model_name=model_name,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        class_to_idx=class_to_idx,
        config=cfg_snapshot,
        output_dirs=dirs,
        logger=logger,
    )

    resume_path = (dirs["checkpoints"] / model_name / "last_model.pt") if resume else None
    result = trainer.fit(train_loader=train_loader, val_loader=val_loader, resume_from=resume_path)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Phase 2 classification models on Agri-Foundation-145k.")
    parser.add_argument("--config", type=str, required=True, help="Path to training_config.yaml")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["all"],
        help="One or more of: resnet50 efficientnetv2_s convnext_tiny vit_s16 all",
    )
    parser.add_argument("--data-root", type=str, default=None, help="Override paths.data_root")
    parser.add_argument("--manifest-dir", type=str, default=None, help="Override paths.manifest_dir")
    parser.add_argument("--output-dir", type=str, default=None, help="Override paths.output_dir")
    parser.add_argument("--epochs", type=int, default=None, help="Override training.epochs")
    parser.add_argument("--num-workers", type=int, default=None, help="Override data.num_workers")
    parser.add_argument("--resume", action="store_true", help="Resume each model from last_model.pt if present")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.data_root:
        cfg["paths"]["data_root"] = args.data_root
    if args.manifest_dir:
        cfg["paths"]["manifest_dir"] = args.manifest_dir
    if args.output_dir:
        cfg["paths"]["output_dir"] = args.output_dir
    if args.epochs is not None:
        cfg["training"]["epochs"] = int(args.epochs)
    if args.num_workers is not None:
        cfg["data"]["num_workers"] = int(args.num_workers)

    selected: List[str] = list(SUPPORTED_MODELS) if "all" in args.models else args.models
    for m in selected:
        if m not in SUPPORTED_MODELS:
            raise ValueError(f"Unknown model '{m}'. Supported: {SUPPORTED_MODELS}")

    results = {}
    for m in selected:
        if not bool(cfg["models"].get(m, {}).get("enabled", True)):
            continue
        results[m] = train_single_model(cfg, model_name=m, resume=args.resume)

    out_summary = ensure_output_structure(cfg["paths"]["output_dir"])["configurations"] / "training_run_summary.json"
    out_summary.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
