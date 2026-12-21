"""PyTorch Dataset for Agri-Foundation-145k using frozen Phase 1.5 CSV manifests."""

from __future__ import annotations

import csv
import json
import logging
import os
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


def resolve_image_path(data_root: Path, release_path: str) -> Path:
    """Resolve a manifest `release_path` cleanly on Kaggle or local filesystems.

    Handles both layouts:
      1. `<data_root>/data/<class>/<image>.jpg` (standard Kaggle / local upload)
      2. `<data_root>/<class>/<image>.jpg` (if only contents of `data/` were uploaded)
    """
    norm_rel = release_path.replace("\\", "/").lstrip("/")
    p1 = data_root / norm_rel
    if p1.exists():
        return p1
    if norm_rel.startswith("data/"):
        p2 = data_root / norm_rel[len("data/"):]
        if p2.exists():
            return p2
    # Return canonical expected path so missing-file reports are clear and consistent
    return p1


def build_class_mapping(
    train_manifest_path: str | Path,
    save_path: Optional[str | Path] = None,
) -> Tuple[Dict[str, int], Dict[int, str]]:
    """Build deterministic alphabetical class_to_idx strictly from `classification_train.csv`.

    Ensures all four architectures share identical 0..154 class indices.
    """
    train_manifest_path = Path(train_manifest_path)
    if not train_manifest_path.exists():
        raise FileNotFoundError(f"Training manifest not found: {train_manifest_path}")

    labels = set()
    with open(train_manifest_path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            labels.add(row["effective_label"])

    sorted_labels = sorted(labels)
    class_to_idx = {lbl: idx for idx, lbl in enumerate(sorted_labels)}
    idx_to_class = {idx: lbl for lbl, idx in class_to_idx.items()}

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "num_classes": len(class_to_idx),
            "source_manifest": train_manifest_path.name,
            "class_to_idx": class_to_idx,
            "idx_to_class": {str(k): v for k, v in idx_to_class.items()},
        }
        save_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return class_to_idx, idx_to_class


def load_class_mapping(mapping_path: str | Path) -> Tuple[Dict[str, int], Dict[int, str]]:
    """Load a previously saved `class_to_idx.json` mapping."""
    mapping_path = Path(mapping_path)
    data = json.loads(mapping_path.read_text(encoding="utf-8"))
    class_to_idx = {str(k): int(v) for k, v in data["class_to_idx"].items()}
    idx_to_class = {int(v): str(k) for k, v in class_to_idx.items()}
    return class_to_idx, idx_to_class


def compute_class_counts(
    manifest_path: str | Path,
    class_to_idx: Dict[str, int],
) -> List[int]:
    """Count images per class index from a manifest CSV."""
    counts = [0] * len(class_to_idx)
    with open(manifest_path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            lbl = row["effective_label"]
            if lbl in class_to_idx:
                counts[class_to_idx[lbl]] += 1
    return counts


class AgriFoundationDataset(Dataset):
    """Manifest-driven PyTorch Dataset for Agri-Foundation-145k classification.

    Returns `(image_tensor, label_idx)` by default, or `(image_tensor, label_idx, meta)`
    when `return_meta=True`. Records missing/unknown/corrupt samples explicitly.
    """

    def __init__(
        self,
        manifest_path: str | Path,
        data_root: str | Path,
        class_to_idx: Dict[str, int],
        transform: Optional[Callable] = None,
        corrupt_image_policy: str = "skip_and_log",
        unknown_class_policy: str = "raise",
        verify_paths: bool = False,
        max_missing_ratio: float = 0.0,
        return_meta: bool = False,
        corrupt_log_path: Optional[str | Path] = None,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.data_root = Path(data_root)
        self.class_to_idx = class_to_idx
        self.transform = transform
        self.corrupt_image_policy = corrupt_image_policy
        self.unknown_class_policy = unknown_class_policy
        self.return_meta = return_meta
        self.corrupt_log_path = Path(corrupt_log_path) if corrupt_log_path is not None else None

        if not self.manifest_path.exists():
            raise FileNotFoundError(f"Manifest not found: {self.manifest_path}")
        if not self.data_root.exists():
            raise FileNotFoundError(
                f"Dataset root not found: {self.data_root}. "
                "Update `paths.data_root` in training_config.yaml or pass --data-root."
            )

        self.samples: List[Dict] = []
        self.skipped_unknown_classes: Dict[str, int] = {}
        self.missing_files: List[str] = []
        self.corrupt_files: List[str] = []
        self.duplicate_group_ids: set[str] = set()

        total_rows = 0
        with open(self.manifest_path, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                total_rows += 1
                lbl = row["effective_label"]
                if lbl not in self.class_to_idx:
                    if self.unknown_class_policy == "skip_and_report":
                        self.skipped_unknown_classes[lbl] = self.skipped_unknown_classes.get(lbl, 0) + 1
                        continue
                    raise ValueError(
                        f"Unknown effective_label '{lbl}' in {self.manifest_path.name} "
                        "(not present in training class_to_idx)."
                    )

                img_path = resolve_image_path(self.data_root, row["release_path"])
                if verify_paths and not img_path.exists():
                    self.missing_files.append(row["release_path"])
                    continue

                gid = row.get("duplicate_group_id", "")
                self.duplicate_group_ids.add(gid)
                self.samples.append({
                    "path": img_path,
                    "release_path": row["release_path"],
                    "label_idx": self.class_to_idx[lbl],
                    "effective_label": lbl,
                    "original_class": row.get("original_class", lbl),
                    "source": row.get("source", ""),
                    "duplicate_group_id": gid,
                })

        if verify_paths and total_rows > 0:
            missing_ratio = len(self.missing_files) / total_rows
            if missing_ratio > max_missing_ratio:
                sample_missing = self.missing_files[:5]
                raise FileNotFoundError(
                    f"{len(self.missing_files)}/{total_rows} files missing for "
                    f"{self.manifest_path.name} (exceeds max_missing_ratio={max_missing_ratio}). "
                    f"Examples: {sample_missing}"
                )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        sample = self.samples[idx]
        img_path: Path = sample["path"]
        try:
            with Image.open(img_path) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                image = im.copy()
        except Exception as exc:
            self.corrupt_files.append(sample["release_path"])
            self._record_corrupt_worker_safe(sample["release_path"], img_path, str(exc))
            logger.warning("Corrupt/unreadable image: %s (%s)", img_path, exc)
            if self.corrupt_image_policy == "raise":
                raise RuntimeError(f"Unreadable image: {img_path}") from exc
            # Return None so `safe_collate_fn` explicitly filters out this sample
            return None

        if self.transform is not None:
            image = self.transform(image)

        target = int(sample["label_idx"])
        if self.return_meta:
            meta = {
                "release_path": sample["release_path"],
                "effective_label": sample["effective_label"],
                "source": sample["source"],
                "duplicate_group_id": sample["duplicate_group_id"],
            }
            return image, target, meta
        return image, target

    def _record_corrupt_worker_safe(self, release_path: str, img_path: Path, error: str) -> None:
        """Persist corrupt-file records to a per-PID JSONL file so DataLoader workers never lose them."""
        if self.corrupt_log_path is None:
            return
        try:
            self.corrupt_log_path.parent.mkdir(parents=True, exist_ok=True)
            pid = os.getpid()
            worker_file = self.corrupt_log_path.with_name(
                f"{self.corrupt_log_path.stem}.pid{pid}.jsonl"
            )
            entry = {
                "release_path": release_path,
                "path": str(img_path),
                "error": error,
                "pid": pid,
            }
            with open(worker_file, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry) + "\n")
        except Exception as log_exc:
            logger.warning("Failed to write corrupt-file record for %s: %s", release_path, log_exc)


def clear_corrupt_worker_logs(corrupt_log_path: str | Path | None) -> None:
    """Remove stale per-PID corrupt worker JSONL files before a fresh (non-resume) run."""
    if corrupt_log_path is None:
        return
    p = Path(corrupt_log_path)
    if not p.parent.exists():
        return
    for wf in p.parent.glob(f"{p.stem}.pid*.jsonl"):
        try:
            wf.unlink()
        except OSError:
            pass


def collect_corrupt_records(
    corrupt_log_path: str | Path | None,
    in_memory_paths: Optional[List[str]] = None,
) -> List[Dict[str, str]]:
    """Aggregate deduplicated corrupt-image records across all DataLoader worker PID logs."""
    by_rel: Dict[str, Dict[str, str]] = {}
    if corrupt_log_path is not None:
        p = Path(corrupt_log_path)
        if p.parent.exists():
            for wf in sorted(p.parent.glob(f"{p.stem}.pid*.jsonl")):
                try:
                    with open(wf, "r", encoding="utf-8") as fh:
                        for line in fh:
                            line = line.strip()
                            if not line:
                                continue
                            rec = json.loads(line)
                            rel = str(rec.get("release_path", ""))
                            if rel and rel not in by_rel:
                                by_rel[rel] = {
                                    "release_path": rel,
                                    "path": str(rec.get("path", "")),
                                    "error": str(rec.get("error", "")),
                                }
                except Exception as exc:
                    logger.warning("Could not read worker corrupt log %s: %s", wf, exc)

    for rel in (in_memory_paths or []):
        if rel not in by_rel:
            by_rel[rel] = {"release_path": rel, "path": "", "error": ""}

    return [by_rel[k] for k in sorted(by_rel.keys())]


def safe_collate_fn(batch):
    """Collate function that drops unreadable (`None`) items safely and keeps batch valid."""
    valid = [item for item in batch if item is not None]
    if not valid:
        return None
    if len(valid[0]) == 3:
        imgs = torch.stack([v[0] for v in valid], dim=0)
        targets = torch.tensor([v[1] for v in valid], dtype=torch.long)
        metas = [v[2] for v in valid]
        return imgs, targets, metas
    imgs = torch.stack([v[0] for v in valid], dim=0)
    targets = torch.tensor([v[1] for v in valid], dtype=torch.long)
    return imgs, targets
