"""Structured console + file logging and output directory creation."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Dict

MODEL_SUBDIRS = ("resnet50", "efficientnetv2_s", "convnext_tiny", "vit_s16")


def ensure_output_structure(output_dir: str | Path) -> Dict[str, Path]:
    """Create the standardized Kaggle/local Phase 2 output directory tree."""
    root = Path(output_dir)
    dirs = {
        "root": root,
        "checkpoints": root / "checkpoints",
        "histories": root / "histories",
        "metrics": root / "metrics",
        "confusion_matrices": root / "confusion_matrices",
        "comparison": root / "comparison",
        "configurations": root / "configurations",
        "logs": root / "logs",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    for m in MODEL_SUBDIRS:
        (dirs["checkpoints"] / m).mkdir(parents=True, exist_ok=True)
    return dirs


def setup_logger(
    name: str,
    log_file: Path | None = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """Configure a logger writing formatted messages to stdout and optionally a file."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    if logger.handlers:
        logger.handlers.clear()

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    sh = logging.StreamHandler(sys.stdout)
    sh.setLevel(level)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setLevel(level)
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    return logger
