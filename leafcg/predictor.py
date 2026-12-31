"""Inference: each task takes the label of the most similar library image (no retraining)."""
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from . import config, dataset_config as dc
from .core import mlc_score, read_manifest
from .data import (LabelMapper, encode, eval_tf, load_curated_split,
                   load_library_manifest, select_curated_library)
from .model import load_encoder


class Predictor:
    def __init__(self, out="outputs", library="data/library.csv", suffix=None, fraction=1.0,
                 extra=None, tasks=None, library_rows=None, dataset_source=None,
                 dataset_root=None, library_ref=None,
                 exif_transpose=config.USE_EXIF_TRANSPOSE):
        """suffix: None = use *_cda.pth when present; '' = Stage I; '_full' = ablation.

        dataset_source:
            - 'curated': reads Agri-Foundation-v1 train split via `dataset_config`
              (no severity task, never reads legacy `data/library.csv`).
            - None / 'legacy': backward-compatible CSV manifest mode.
        """
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dataset_source = dataset_source or "legacy"
        self.exif_transpose = exif_transpose

        if self.dataset_source == "curated":
            self.tasks = tuple(tasks) if tasks is not None else (config.DEFAULT_CURATED_TASK,)
            bad = [t for t in self.tasks if t not in config.CURATED_TASKS]
            if bad:
                raise ValueError(
                    f"Unsupported task(s) for curated Predictor: {bad}. "
                    f"Allowed: {config.CURATED_TASKS}")
            if library_rows is not None:
                self.library = list(library_rows)
            elif library_ref is not None:
                self.library, _ = load_library_manifest(library_ref, dataset_root=dataset_root)
            else:
                auto_ref = Path(out) / f"{self.tasks[0]}_library.json"
                if auto_ref.is_file() and fraction == 1.0:
                    self.library, _ = load_library_manifest(auto_ref, dataset_root=dataset_root)
                else:
                    root = dc.resolve_dataset_root(dataset_root)
                    train_rows = load_curated_split("train", root, verify_labels=config.VERIFY_LABELS)
                    lib_frac = min(max(fraction, 0.0), 1.0)
                    self.library, _, _ = select_curated_library(
                        train_rows, task=self.tasks[0], fraction=lib_frac, seed=42,
                        share_singleton_groups=True)
        else:
            self.tasks = tuple(tasks) if tasks is not None else config.TASKS
            if library_rows is not None:
                self.library = list(library_rows)
            else:
                self.library = read_manifest(library)
                if fraction < 1:
                    from .core import select_library
                    self.library = select_library(self.library, fraction)[0]
                if extra and Path(extra).exists():
                    self.library = self.library + read_manifest(extra)

        thresholds = Path(out) / "thresholds.json"
        self.thresholds = json.loads(thresholds.read_text(encoding="utf-8")) if thresholds.exists() else {}
        self.models = {}
        self.label_maps = {}
        for task in self.tasks:
            path = Path(out) / f"{task}{suffix or ''}.pth"
            if suffix is None and (Path(out) / f"{task}_cda.pth").exists():
                path = Path(out) / f"{task}_cda.pth"
            if not path.exists():
                raise FileNotFoundError(f"{path} not found. Train this task first.")
            enc, ckpt = load_encoder(path, self.device)
            if "label_map" in ckpt:
                self.label_maps[task] = LabelMapper.from_dict(ckpt["label_map"])
            g, _, m = encode(enc, self.library, self.device, workers=0,
                             exif_transpose=self.exif_transpose)
            self.models[task] = (enc, ckpt["alpha"], g, m)

    @torch.no_grad()
    def predict(self, pil_image):
        x = eval_tf(pil_image.convert("RGB"))[None].to(self.device)
        result = {}
        for task, (enc, alpha, lib_g, lib_m) in self.models.items():
            cls, patches = enc(x)
            z = F.normalize(patches, dim=-1)
            w = torch.softmax(enc.phi(patches), 1)
            sims = mlc_score(F.normalize(cls, dim=-1), (w * z).sum(1), lib_g, lib_m, alpha)[0]
            score, i = sims.max(0)
            match = self.library[int(i)]
            # Patch contributions to the match, for the heatmap
            heat = (w[0, :, 0] * (z[0] @ lib_m[i])).reshape(enc.side, enc.side)
            heat = (heat - heat.min()) / (heat.max() - heat.min() + 1e-8)
            entry = {
                "label": match[task],
                "similarity": float(score),
                "match": match["path"],
                "unknown": float(score) < self.thresholds.get(task, float("-inf")),
                "heatmap": heat.cpu().numpy(),
            }
            if dc.CLASS_ID_COL in match and match[dc.CLASS_ID_COL] != "":
                entry["class_id"] = int(match[dc.CLASS_ID_COL])
            result[task] = entry
        return result
