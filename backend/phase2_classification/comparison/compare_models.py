"""Compare all trained Phase 2 architectures across validation, internal test, and external PlantDoc."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..models import SUPPORTED_MODELS
from ..utils.logging import ensure_output_structure, setup_logger


def _load_metrics(metrics_dir: Path, model_name: str, stage: str) -> Dict[str, Any] | None:
    p = metrics_dir / f"{model_name}_{stage}_metrics.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _plot_bar_metric(
    df: pd.DataFrame,
    metric_col: str,
    ylabel: str,
    title: str,
    out_path: Path,
) -> None:
    if df.empty or metric_col not in df.columns:
        return
    stages = list(df["stage"].unique())
    models = list(df["model_name"].unique())
    x = np.arange(len(models))
    width = 0.8 / max(len(stages), 1)

    fig, ax = plt.subplots(figsize=(10, 5), dpi=140)
    for i, st in enumerate(stages):
        sub = df[df["stage"] == st].set_index("model_name")
        vals = [float(sub.loc[m, metric_col]) if m in sub.index else 0.0 for m in models]
        offset = (i - (len(stages) - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width=width, label=st)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2.0, v, f"{v:.3f}", ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=10)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close(fig)


def _plot_training_curves(histories_dir: Path, models: List[str], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=140)
    plotted = False
    for m in models:
        hp = histories_dir / f"{m}_history.csv"
        if not hp.exists():
            continue
        hdf = pd.read_csv(hp)
        if hdf.empty:
            continue
        plotted = True
        axes[0].plot(hdf["epoch"], hdf["train_loss"], linestyle="--", alpha=0.7, label=f"{m} (train)")
        axes[0].plot(hdf["epoch"], hdf["val_loss"], linestyle="-", linewidth=1.8, label=f"{m} (val)")
        axes[1].plot(hdf["epoch"], hdf["val_macro_f1"], linestyle="-", linewidth=1.8, label=f"{m} (val mF1)")

    if not plotted:
        plt.close(fig)
        return

    axes[0].set_title("Training & Validation Loss", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=7)

    axes[1].set_title("Validation Macro F1", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro F1")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close(fig)


def _build_per_class_comparison(
    metrics_dir: Path,
    models: List[str],
    stage: str,
    out_csv: Path,
) -> None:
    merged = None
    for m in models:
        p = metrics_dir / f"{m}_{stage}_per_class.csv"
        if not p.exists():
            continue
        pdf = pd.read_csv(p)[["class_idx", "effective_label", "support", "precision", "recall", "f1_score"]]
        pdf = pdf.rename(
            columns={
                "precision": f"{m}_precision",
                "recall": f"{m}_recall",
                "f1_score": f"{m}_f1",
            }
        )
        if merged is None:
            merged = pdf
        else:
            merged = merged.merge(pdf.drop(columns=["support"]), on=["class_idx", "effective_label"], how="outer")
    if merged is not None:
        merged.to_csv(out_csv, index=False)


def compare_all_models(
    output_dir: str | Path,
    models: List[str] | None = None,
    stages: List[str] | None = None,
) -> Dict[str, Any]:
    """Aggregate metrics, histories, and per-class CSVs across all trained architectures."""
    dirs = ensure_output_structure(output_dir)
    logger = setup_logger("compare_models", dirs["logs"] / "compare_models.log")
    models = models or list(SUPPORTED_MODELS)
    stages = stages or ["validation", "internal_test", "external_plantdoc"]

    summary_rows: List[Dict[str, Any]] = []
    for m in models:
        for st in stages:
            data = _load_metrics(dirs["metrics"], m, st)
            if data is None:
                continue
            met = data["metrics"]
            lat = data["latency"]
            summary_rows.append({
                "model_name": m,
                "stage": st,
                "num_samples": met["num_samples"],
                "num_classes_present": met["num_classes_present_in_eval"],
                "accuracy": met["accuracy"],
                "macro_precision": met["macro_precision"],
                "macro_recall": met["macro_recall"],
                "macro_f1": met["macro_f1"],
                "present_classes_macro_f1": met["present_classes_macro_f1"],
                "weighted_f1": met["weighted_f1"],
                "total_params": data["params"]["total_params"],
                "checkpoint_size_mb": data["checkpoint_size_mb"],
                "latency_mean_ms": lat["mean_ms"],
                "latency_p95_ms": lat["p95_ms"],
                "fps_approx": lat["fps_approx"],
                "best_epoch": data.get("checkpoint_epoch"),
            })

    comp_dir = dirs["comparison"]
    df = pd.DataFrame(summary_rows)
    csv_path = comp_dir / "model_comparison_summary.csv"
    json_path = comp_dir / "model_comparison_summary.json"
    df.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")

    # Generate comparison figures
    _plot_bar_metric(df, "accuracy", "Accuracy", "Accuracy Comparison by Architecture & Stage", comp_dir / "comparison_accuracy.png")
    _plot_bar_metric(df, "macro_f1", "Macro F1 (155 classes)", "Macro F1 Comparison by Architecture & Stage", comp_dir / "comparison_macro_f1.png")
    _plot_bar_metric(df, "weighted_f1", "Weighted F1", "Weighted F1 Comparison by Architecture & Stage", comp_dir / "comparison_weighted_f1.png")
    _plot_training_curves(dirs["histories"], models, comp_dir / "training_curves_all_models.png")

    # Model size & latency comparison (one bar per model using first available stage)
    if not df.empty:
        uniq_df = df.drop_duplicates(subset=["model_name"])
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=140)
        axes[0].bar(uniq_df["model_name"], uniq_df["checkpoint_size_mb"], color="#2b6cb0")
        axes[0].set_title("Checkpoint Size (MiB)", fontweight="bold")
        axes[0].set_ylabel("Size (MiB)")
        axes[0].grid(axis="y", alpha=0.3)

        axes[1].bar(uniq_df["model_name"], uniq_df["latency_mean_ms"], color="#d97706")
        axes[1].set_title("Single-Image Inference Latency (ms)", fontweight="bold")
        axes[1].set_ylabel("Mean Latency (ms)")
        axes[1].grid(axis="y", alpha=0.3)

        plt.tight_layout()
        plt.savefig(comp_dir / "comparison_size_and_latency.png")
        plt.close(fig)

    # Per-class comparisons for each evaluated stage
    for st in stages:
        _build_per_class_comparison(
            dirs["metrics"], models, st, comp_dir / f"per_class_comparison_{st}.csv"
        )

    logger.info("Saved Phase 2 comparison artifacts under %s (%d rows).", comp_dir, len(summary_rows))
    return {"summary_csv": str(csv_path), "summary_json": str(json_path), "rows": len(summary_rows)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare all evaluated Phase 2 classification models.")
    parser.add_argument("--output-dir", type=str, required=True, help="Root output directory (e.g. /kaggle/working/plant_disease_phase2)")
    parser.add_argument("--models", nargs="+", default=list(SUPPORTED_MODELS), choices=SUPPORTED_MODELS)
    parser.add_argument("--stages", nargs="+", default=["validation", "internal_test", "external_plantdoc"])
    args = parser.parse_args()
    compare_all_models(args.output_dir, models=args.models, stages=args.stages)


if __name__ == "__main__":
    main()
