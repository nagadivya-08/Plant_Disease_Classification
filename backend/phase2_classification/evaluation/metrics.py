"""Classification metrics and single-image inference latency benchmarking."""

from __future__ import annotations

import time
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    idx_to_class: Dict[int, str],
) -> Dict[str, Any]:
    """Compute overall and per-class classification metrics."""
    num_classes = len(idx_to_class)
    labels = list(range(num_classes))

    acc = float(accuracy_score(y_true, y_pred)) if len(y_true) else 0.0
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    p_wt, r_wt, f1_wt, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )
    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )

    per_class: List[Dict[str, Any]] = []
    for idx in labels:
        per_class.append({
            "class_idx": idx,
            "effective_label": idx_to_class[idx],
            "precision": round(float(p_cls[idx]), 6),
            "recall": round(float(r_cls[idx]), 6),
            "f1_score": round(float(f1_cls[idx]), 6),
            "support": int(sup_cls[idx]),
        })

    # Also report macro metrics restricted to classes actually present in y_true
    # (essential for external PlantDoc where only a subset of the 155 classes appear)
    present_labels = sorted(set(int(x) for x in y_true))
    if present_labels:
        p_pres, r_pres, f1_pres, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=present_labels, average="macro", zero_division=0
        )
    else:
        p_pres = r_pres = f1_pres = 0.0

    return {
        "num_samples": int(len(y_true)),
        "num_classes_total": num_classes,
        "num_classes_present_in_eval": len(present_labels),
        "accuracy": round(acc, 6),
        "macro_precision": round(float(p_macro), 6),
        "macro_recall": round(float(r_macro), 6),
        "macro_f1": round(float(f1_macro), 6),
        "present_classes_macro_precision": round(float(p_pres), 6),
        "present_classes_macro_recall": round(float(r_pres), 6),
        "present_classes_macro_f1": round(float(f1_pres), 6),
        "weighted_precision": round(float(p_wt), 6),
        "weighted_recall": round(float(r_wt), 6),
        "weighted_f1": round(float(f1_wt), 6),
        "per_class": per_class,
    }


@torch.no_grad()
def benchmark_inference_latency(
    model: nn.Module,
    image_size: int,
    device: torch.device,
    warmup_runs: int = 10,
    measure_runs: int = 50,
    use_amp: bool = False,
) -> Dict[str, Any]:
    """Measure single-image (batch_size=1) inference latency in milliseconds."""
    model.eval()
    dummy = torch.randn(1, 3, image_size, image_size, device=device)

    for _ in range(max(warmup_runs, 1)):
        with torch.amp.autocast(device_type=device.type, enabled=(use_amp and device.type == "cuda")):
            _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()

    times_ms: List[float] = []
    for _ in range(max(measure_runs, 1)):
        t0 = time.perf_counter()
        with torch.amp.autocast(device_type=device.type, enabled=(use_amp and device.type == "cuda")):
            _ = model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "device": str(device),
        "batch_size": 1,
        "image_size": image_size,
        "warmup_runs": warmup_runs,
        "measure_runs": measure_runs,
        "mean_ms": round(float(arr.mean()), 3),
        "median_ms": round(float(np.median(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "std_ms": round(float(arr.std()), 3),
        "fps_approx": round(float(1000.0 / max(arr.mean(), 1e-6)), 2),
    }
