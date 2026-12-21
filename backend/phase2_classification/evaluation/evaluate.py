"""Standalone evaluation runner for validation, internal test, and isolated external PlantDoc."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import yaml
from tqdm.auto import tqdm

from ..data.dataloader import build_eval_loader
from ..data.dataset import collect_corrupt_records, load_class_mapping
from ..models import SUPPORTED_MODELS, build_model
from ..utils.checkpoint import count_parameters, get_checkpoint_size_mb, load_checkpoint
from ..utils.logging import ensure_output_structure, setup_logger
from ..utils.reproducibility import get_device, set_global_seed
from .confusion_matrix import save_confusion_matrix
from .metrics import benchmark_inference_latency, compute_classification_metrics

STAGE_TO_MANIFEST_KEY = {
    "validation": "val_manifest",
    "internal_test": "test_manifest",
    "external_plantdoc": "external_plantdoc_manifest",
}


def evaluate_model(
    cfg: Dict[str, Any],
    model_name: str,
    stage: str,
    checkpoint_path: Path | None = None,
    class_mapping_path: Path | None = None,
    logger=None,
) -> Dict[str, Any]:
    """Evaluate a trained checkpoint on one isolated stage (`validation`, `internal_test`, or `external_plantdoc`)."""
    if stage not in STAGE_TO_MANIFEST_KEY:
        raise ValueError(f"Unsupported stage '{stage}'. Expected one of {tuple(STAGE_TO_MANIFEST_KEY)}.")

    dirs = ensure_output_structure(cfg["paths"]["output_dir"])
    if logger is None:
        logger = setup_logger(f"eval_{model_name}_{stage}", dirs["logs"] / f"eval_{model_name}_{stage}.log")

    set_global_seed(
        seed=int(cfg["experiment"].get("seed", 42)),
        deterministic=bool(cfg["experiment"].get("deterministic", True)),
        cudnn_benchmark=bool(cfg["experiment"].get("cudnn_benchmark", False)),
    )
    device = get_device()
    model_cfg = cfg["models"][model_name]

    ckpt_path = Path(checkpoint_path) if checkpoint_path else (dirs["checkpoints"] / model_name / "best_model.pt")
    map_path = Path(class_mapping_path) if class_mapping_path else (dirs["configurations"] / "class_to_idx.json")
    class_to_idx, idx_to_class = load_class_mapping(map_path)

    model = build_model(model_name, num_classes=len(class_to_idx), model_cfg=model_cfg, pretrained=False)
    ckpt = load_checkpoint(ckpt_path, model, map_location=device)
    model.to(device).eval()

    manifest_path = Path(cfg["paths"]["manifest_dir"]) / cfg["paths"][STAGE_TO_MANIFEST_KEY[stage]]
    unknown_policy = (
        str(cfg["evaluation"].get("external_unknown_class_policy", "skip_and_report"))
        if stage == "external_plantdoc"
        else "raise"
    )
    corrupt_log_path = dirs["logs"] / f"{model_name}_{stage}_corrupt_workers.jsonl"
    loader, ds = build_eval_loader(
        cfg=cfg,
        model_name=model_name,
        manifest_path=manifest_path,
        class_to_idx=class_to_idx,
        unknown_class_policy=unknown_policy,
        return_meta=False,
        corrupt_log_path=corrupt_log_path,
    )

    if ds.skipped_unknown_classes:
        logger.warning(
            "[%s | %s] Skipped %d samples from external-only classes absent from internal 155 labels: %s",
            model_name, stage, sum(ds.skipped_unknown_classes.values()), ds.skipped_unknown_classes,
        )

    use_amp = bool(cfg["training"].get("mixed_precision", True)) and device.type == "cuda"
    all_preds: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []

    with torch.no_grad():
        for batch in tqdm(loader, desc=f"[{model_name}] Eval {stage}", leave=False):
            if batch is None:
                continue
            images = batch[0].to(device, non_blocking=True)
            targets = batch[1]
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
            all_preds.append(logits.argmax(dim=1).cpu().numpy())
            all_targets.append(targets.numpy())

    y_pred = np.concatenate(all_preds) if all_preds else np.array([], dtype=np.int64)
    y_true = np.concatenate(all_targets) if all_targets else np.array([], dtype=np.int64)

    metrics = compute_classification_metrics(y_true, y_pred, idx_to_class)
    params = count_parameters(model)
    ckpt_mb = get_checkpoint_size_mb(ckpt_path)
    latency = benchmark_inference_latency(
        model=model,
        image_size=int(model_cfg["image_size"]),
        device=device,
        warmup_runs=int(cfg["evaluation"].get("latency_warmup_runs", 10)),
        measure_runs=int(cfg["evaluation"].get("latency_measure_runs", 50)),
        use_amp=use_amp,
    )

    cm_paths = save_confusion_matrix(
        y_true=y_true,
        y_pred=y_pred,
        idx_to_class=idx_to_class,
        out_prefix=dirs["confusion_matrices"] / f"{model_name}_{stage}_cm",
        title=f"{model_name} — {stage}",
    )

    # Export per-class metrics CSV separately for easy comparison across models
    per_class_rows = metrics.pop("per_class")
    per_class_csv = dirs["metrics"] / f"{model_name}_{stage}_per_class.csv"
    with open(per_class_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_class_rows[0].keys()))
        w.writeheader()
        w.writerows(per_class_rows)

    corrupt_records = collect_corrupt_records(
        corrupt_log_path,
        in_memory_paths=ds.corrupt_files,
    )
    corrupt_json_path = None
    if corrupt_records:
        corrupt_json_path = dirs["logs"] / f"{model_name}_{stage}_corrupt.json"
        corrupt_json_path.write_text(json.dumps(corrupt_records, indent=2), encoding="utf-8")
        logger.warning(
            "[%s | %s] %d corrupt/unreadable images skipped (saved to %s).",
            model_name, stage, len(corrupt_records), corrupt_json_path,
        )

    full_report = {
        "model_name": model_name,
        "stage": stage,
        "manifest": manifest_path.name,
        "checkpoint": str(ckpt_path),
        "checkpoint_epoch": ckpt.get("epoch"),
        "checkpoint_size_mb": ckpt_mb,
        "params": params,
        "image_size": int(model_cfg["image_size"]),
        "metrics": metrics,
        "latency": latency,
        "skipped_unknown_classes": ds.skipped_unknown_classes,
        "missing_files_count": len(ds.missing_files),
        "corrupt_files_count": len(corrupt_records),
        "corrupt_files_report": str(corrupt_json_path) if corrupt_json_path else None,
        "per_class_csv": str(per_class_csv),
        "confusion_matrix": cm_paths,
        "note": (
            "External domain-shift evaluation on known classes only; does NOT measure unseen-disease performance."
            if stage == "external_plantdoc"
            else (
                "Held-out internal test evaluation (do NOT use for hyperparameter tuning or model selection)."
                if stage == "internal_test"
                else "Validation evaluation used for checkpoint/model selection."
            )
        ),
    }

    report_path = dirs["metrics"] / f"{model_name}_{stage}_metrics.json"
    report_path.write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    logger.info(
        "[%s | %s] acc=%.4f | macro_f1=%.4f (present=%.4f) | weighted_f1=%.4f | latency=%.2fms | ckpt=%.1fMB",
        model_name, stage, metrics["accuracy"], metrics["macro_f1"],
        metrics["present_classes_macro_f1"], metrics["weighted_f1"],
        latency["mean_ms"], ckpt_mb,
    )
    return full_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a Phase 2 classification checkpoint.")
    parser.add_argument("--config", type=str, required=True, help="Path to training_config.yaml")
    parser.add_argument("--model", type=str, required=True, choices=SUPPORTED_MODELS)
    parser.add_argument("--stage", type=str, required=True, choices=tuple(STAGE_TO_MANIFEST_KEY))
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional checkpoint path override")
    parser.add_argument("--data-root", type=str, default=None, help="Override paths.data_root")
    parser.add_argument("--manifest-dir", type=str, default=None, help="Override paths.manifest_dir")
    parser.add_argument("--output-dir", type=str, default=None, help="Override paths.output_dir")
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
    evaluate_model(cfg=cfg, model_name=args.model, stage=args.stage, checkpoint_path=args.checkpoint)


if __name__ == "__main__":
    main()
