"""Confusion matrix computation, machine-readable export, and visual heatmap plotting."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix


def save_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    idx_to_class: Dict[int, str],
    out_prefix: Path,
    title: str,
) -> Dict[str, str]:
    """Save raw and row-normalized confusion matrices (.npy, .csv, and .png).

    For 155 classes, axis labels are omitted on the full matrix heatmap to keep it readable;
    full class labels are preserved in the exported CSV.
    """
    out_prefix = Path(out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    num_classes = len(idx_to_class)
    labels = list(range(num_classes))
    names = [idx_to_class[i] for i in labels]

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, np.maximum(row_sums, 1), dtype=np.float64)

    npy_raw = out_prefix.with_name(f"{out_prefix.name}_raw.npy")
    npy_norm = out_prefix.with_name(f"{out_prefix.name}_norm.npy")
    csv_raw = out_prefix.with_name(f"{out_prefix.name}_raw.csv")
    png_path = out_prefix.with_name(f"{out_prefix.name}.png")

    np.save(npy_raw, cm)
    np.save(npy_norm, cm_norm)

    with open(csv_raw, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["true\\pred"] + names)
        for i, name in enumerate(names):
            w.writerow([name] + cm[i].tolist())

    fig, ax = plt.subplots(figsize=(10, 9), dpi=140)
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(f"{title}\n(Row-normalized; {num_classes} classes)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Predicted Class Index")
    ax.set_ylabel("True Class Index")
    if num_classes <= 30:
        ticks = np.arange(num_classes)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels(names, rotation=90, fontsize=6)
        ax.set_yticklabels(names, fontsize=6)
    plt.tight_layout()
    plt.savefig(png_path)
    plt.close(fig)

    return {
        "raw_npy": str(npy_raw),
        "norm_npy": str(npy_norm),
        "raw_csv": str(csv_raw),
        "heatmap_png": str(png_path),
    }
