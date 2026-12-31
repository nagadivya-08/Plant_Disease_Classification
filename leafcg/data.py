"""Dataset loading, Phase 6/6.1 preprocessing transforms, label mapping,
imbalance helpers, reproducibility persistence, and DataLoaders.

Supports the curated Agri-Foundation-v1 manifests via `leafcg.dataset_config`
without modifying dataset files, labels, class IDs, or split assignments.
Legacy helpers remain backward-compatible.
"""
import csv
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset, Sampler, WeightedRandomSampler
from torchvision import transforms

from . import config, dataset_config as dc

_norm = [transforms.ToTensor(), transforms.Normalize(config.MEAN, config.STD)]
SIZE = (config.IMAGE_SIZE, config.IMAGE_SIZE)


def _norm_ops(mean=None, std=None):
    return [
        transforms.ToTensor(),
        transforms.Normalize(config.MEAN if mean is None else mean,
                             config.STD if std is None else std),
    ]


def build_transforms(mode="eval", image_size=config.IMAGE_SIZE,
                     resize_size=None, crop_size=None,
                     mean=None, std=None, aspect_preserving=False,
                     model_name=None):
    """Build Phase 6/6.1 preprocessing transforms ('eval', 'train', or 'multicrop').

    When `model_name` is provided, its validated spec from `config.get_model_spec()`
    supplies resize/crop/normalization/aspect settings automatically.
    """
    if model_name is not None:
        spec = config.get_model_spec(model_name, image_size=image_size if image_size != config.IMAGE_SIZE or model_name in ("leafcg_vit_b_16", "dinov3") else None)
        image_size = spec["image_size"]
        resize_size = spec["resize_size"] if resize_size is None else resize_size
        crop_size = spec["crop_size"] if crop_size is None else crop_size
        mean = spec["mean"] if mean is None else mean
        std = spec["std"] if std is None else std
        aspect_preserving = spec["aspect_preserving"]

    crop_sz = int(crop_size if crop_size is not None else image_size)
    resize_sz = int(resize_size if resize_size is not None else image_size)
    norm_ops = _norm_ops(mean, std)

    if mode == "eval":
        if aspect_preserving and resize_sz != crop_sz:
            return transforms.Compose([
                transforms.Resize(resize_sz),
                transforms.CenterCrop(crop_sz),
            ] + norm_ops)
        return transforms.Compose([transforms.Resize((crop_sz, crop_sz))] + norm_ops)

    if mode == "train":
        if aspect_preserving:
            return transforms.Compose([
                transforms.RandomResizedCrop(crop_sz, scale=(0.7, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.ColorJitter(0.2, 0.2),
            ] + norm_ops)
        return transforms.Compose([
            transforms.Resize((crop_sz, crop_sz)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ColorJitter(0.2, 0.2),
        ] + norm_ops)

    if mode == "multicrop":
        def _crop(scale):
            return transforms.Compose([
                transforms.RandomResizedCrop(crop_sz, scale=scale),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(0.3, 0.3, 0.2),
            ] + norm_ops)
        return _crop((0.4, 1.0)), _crop((0.05, 0.4))

    raise ValueError(f"Unknown transform mode {mode!r}. Expected 'eval', 'train', or 'multicrop'.")


eval_tf = build_transforms("eval")
train_tf = build_transforms("train")


def open_rgb(path, exif_transpose=config.USE_EXIF_TRANSPOSE):
    """Open an image safely as RGB, optionally applying EXIF orientation."""
    with Image.open(path) as img:
        if exif_transpose:
            img = ImageOps.exif_transpose(img)
        return img.convert("RGB")


def adaptive_crop_scales(img_size, min_ref_px=config.MIN_CROP_REF_PX,
                         min_target_px=config.MIN_CROP_TARGET_PX):
    """Compute safe MultiCrop (global_scale, local_scale) tuples for tiny images.

    Prevents sub-10px crops from being upscaled to 256x256 while preserving every image
    and leaving standard images (>= min_ref_px) completely unchanged.
    """
    min_side = max(1, min(img_size))
    if min_side >= min_ref_px:
        return (0.4, 1.0), (0.05, 0.4)
    min_local = min(0.6, max(0.05, (min_target_px / min_side) ** 2))
    max_local = max(0.4, min(1.0, min_local + 0.25))
    min_global = max(0.4, min_local)
    return (min_global, 1.0), (min_local, max_local)


def multi_crop(img, image_size=config.IMAGE_SIZE, local_crops=config.LOCAL_CROPS,
               mean=None, std=None, safe_tiny=True):
    """Two global crops (teacher) and several local crops (student)."""
    global_scale, local_scale = adaptive_crop_scales(img.size) if safe_tiny else ((0.4, 1.0), (0.05, 0.4))
    norm_ops = _norm_ops(mean, std)

    def _crop(scale):
        return transforms.Compose([
            transforms.RandomResizedCrop(image_size, scale=scale),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.3, 0.3, 0.2),
        ] + norm_ops)

    big, small = _crop(global_scale), _crop(local_scale)
    return (torch.stack([big(img) for _ in range(2)]),
            torch.stack([small(img) for _ in range(local_crops)]))


class Images(Dataset):
    def __init__(self, rows, transform=eval_tf, labels=None,
                 exif_transpose=config.USE_EXIF_TRANSPOSE):
        self.rows, self.tf, self.labels = rows, transform, labels
        self.exif_transpose = exif_transpose

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        img = self.tf(open_rgb(self.rows[i]["path"], self.exif_transpose))
        return img, (self.labels[i] if self.labels is not None else 0)


class MultiCrop(Dataset):
    def __init__(self, rows, image_size=config.IMAGE_SIZE,
                 local_crops=config.LOCAL_CROPS,
                 exif_transpose=config.USE_EXIF_TRANSPOSE,
                 mean=None, std=None, safe_tiny=True):
        self.rows = rows
        self.image_size = image_size
        self.local_crops = local_crops
        self.exif_transpose = exif_transpose
        self.mean = mean
        self.std = std
        self.safe_tiny = safe_tiny

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        img = open_rgb(self.rows[i]["path"], self.exif_transpose)
        return multi_crop(img, self.image_size, self.local_crops,
                          mean=self.mean, std=self.std, safe_tiny=self.safe_tiny)


class PKSampler(Sampler):
    """Batches of P classes x K images with imbalance-safe class sampling.

    - `sample_mode="sqrt"` (default): class probability proportional to sqrt(n_c),
      preventing 1-image singletons from repeating ~550x/epoch while still keeping
      valid K-positive pairs for contrastive/triplet learning.
    - `sample_mode="uniform"`: legacy uniform class selection.
    - `max_repeats_per_image`: optional soft cap on how many times a class's images
      may be drawn per epoch (eligible classes reset only if too few remain to fill P).
    - Guarantees `p * k <= batch` whenever `batch >= 1` and prefers sampling without
      replacement within each class when `len(by_class[c]) >= k`.
    """

    def __init__(self, labels, batch, k=4, sample_mode="sqrt",
                 max_repeats_per_image=None, seed=None):
        if batch < 1:
            raise ValueError(f"batch must be >= 1, got {batch}")
        self.by_class = defaultdict(list)
        for i, y in enumerate(labels):
            self.by_class[y].append(i)
        self.classes = sorted(self.by_class)
        self.batch = int(batch)
        self.sample_mode = sample_mode
        self.max_repeats_per_image = max_repeats_per_image
        self.rng = random.Random(seed)

        if sample_mode not in ("sqrt", "uniform"):
            raise ValueError(f"Unknown sample_mode={sample_mode!r}. Use 'sqrt' or 'uniform'.")

        # Guarantee p * k <= batch and valid positive pairs whenever batch >= 2
        n_cls = len(self.classes)
        if n_cls == 0:
            self.p, self.k, self.batches = 0, 0, 0
            return
        if self.batch < 2:
            self.k, self.p = 1, 1
        elif n_cls == 1:
            self.p = 1
            self.k = min(k, self.batch)
        elif self.batch < 4:
            # Too small for P>=2 and K>=2 simultaneously; preserve positive pairs within batch
            self.p = 1
            self.k = self.batch
        else:
            self.k = max(2, min(k, self.batch // 2))
            self.p = min(n_cls, max(2, self.batch // self.k))
            while self.p * self.k > self.batch and self.p > 1:
                self.p -= 1
        self.batches = max(1, len(labels) // (self.p * self.k))

        if sample_mode == "sqrt":
            self.class_weights = [math.sqrt(len(self.by_class[c])) for c in self.classes]
        else:
            self.class_weights = [1.0 for _ in self.classes]

    def __len__(self):
        return self.batches

    def _pick_classes(self, counts_used):
        need = min(self.p, len(self.classes))
        if self.max_repeats_per_image is not None:
            eligible = [
                (c, w) for c, w in zip(self.classes, self.class_weights)
                if counts_used[c] + self.k <= self.max_repeats_per_image * len(self.by_class[c])
            ]
            if len(eligible) < need:
                # Never stall or drop classes; fall back to full pool if exhausted
                eligible = list(zip(self.classes, self.class_weights))
        else:
            eligible = list(zip(self.classes, self.class_weights))

        # Weighted sampling without replacement (Efraimidis-Spirakis key)
        if self.sample_mode == "uniform":
            return self.rng.sample([c for c, _ in eligible], need)
        scored = []
        for c, w in eligible:
            u = max(self.rng.random(), 1e-12)
            scored.append((math.log(u) / w, c))
        scored.sort(reverse=True)
        return [c for _, c in scored[:need]]

    def _sample_from_class(self, c):
        pool = self.by_class[c]
        if len(pool) >= self.k:
            return self.rng.sample(pool, self.k)
        # Small/singleton class: include every unique image at least once, then pad
        out = list(pool)
        self.rng.shuffle(out)
        while len(out) < self.k:
            out.append(self.rng.choice(pool))
        return out

    def __iter__(self):
        counts_used = Counter()
        for _ in range(self.batches):
            chosen = self._pick_classes(counts_used)
            batch_idxs = []
            for c in chosen:
                batch_idxs.extend(self._sample_from_class(c))
                counts_used[c] += self.k
            yield batch_idxs


def compute_class_weights(labels, num_classes, mode="none", beta=0.9999, max_ratio=20.0):
    """Compute mean-normalized per-class weights for CrossEntropyLoss.

    Modes:
      - 'none': returns None
      - 'sqrt_inv': 1 / sqrt(n_c) (recommended balanced default)
      - 'inverse': 1 / n_c (capped at `max_ratio` * min_weight)
      - 'effective_num': (1 - beta) / (1 - beta^n_c) (Cui et al., 2019)
    """
    if mode == "none" or mode is None:
        return None
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=num_classes).astype(np.float64)
    safe = np.maximum(counts, 1.0)
    if mode == "sqrt_inv":
        w = 1.0 / np.sqrt(safe)
    elif mode == "inverse":
        w = 1.0 / safe
    elif mode == "effective_num":
        w = (1.0 - beta) / (1.0 - np.power(beta, safe))
    else:
        raise ValueError(f"Unknown class weight mode={mode!r}. Use 'none', 'sqrt_inv', 'inverse', or 'effective_num'.")
    w[counts == 0] = 0.0
    pos = w > 0
    if pos.any():
        min_w = w[pos].min()
        w[pos] = np.minimum(w[pos], min_w * max_ratio)
        w[pos] /= w[pos].mean()
    return torch.tensor(w, dtype=torch.float32)


def build_weighted_sampler(labels, mode="sqrt", replacement=True, max_repeat_factor=None):
    """Build a smoothed WeightedRandomSampler from integer labels."""
    counts = Counter(labels)
    if mode == "sqrt":
        per_cls = {c: 1.0 / math.sqrt(n) for c, n in counts.items()}
    elif mode == "inverse":
        per_cls = {c: 1.0 / n for c, n in counts.items()}
    else:
        raise ValueError(f"Unknown weighted sampler mode={mode!r}. Use 'sqrt' or 'inverse'.")
    if max_repeat_factor is not None:
        min_w = min(per_cls.values())
        cap = min_w * max_repeat_factor
        per_cls = {c: min(w, cap) for c, w in per_cls.items()}
    weights = [per_cls[y] for y in labels]
    return WeightedRandomSampler(weights, num_samples=len(labels), replacement=replacement)


def compute_accuracy_and_macro_recall(y_true, y_pred):
    """Pure-NumPy accuracy and macro-recall (matches sklearn zero_division=0)."""
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    if len(yt) == 0:
        return 0.0, 0.0
    acc = float((yt == yp).mean())
    classes = np.unique(yt)
    recalls = []
    for c in classes:
        mask = yt == c
        recalls.append(float((yp[mask] == c).mean()))
    return acc, float(np.mean(recalls)) if recalls else 0.0


class LabelMapper:
    """Reversible mapping between original manifest labels and contiguous model indices.

    Original `class_name` and (possibly non-contiguous) `class_id` values are preserved
    verbatim and never modified.
    """

    def __init__(self, task, classes, class_name_to_id=None, class_id_to_name=None):
        self.task = str(task)
        self.classes = [str(c) for c in classes]
        self.label_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.idx_to_label = {i: c for i, c in enumerate(self.classes)}
        self.class_name_to_id = dict(class_name_to_id or {})
        self.class_id_to_name = {int(k): str(v) for k, v in (class_id_to_name or {}).items()}
        self.idx_to_class_id = {}
        self.class_id_to_idx = {}
        if self.task == dc.CLASS_NAME_COL:
            for i, name in self.idx_to_label.items():
                if name in self.class_name_to_id:
                    cid = int(self.class_name_to_id[name])
                    self.idx_to_class_id[i] = cid
                    self.class_id_to_idx[cid] = i
        elif self.task == dc.CLASS_ID_COL:
            for i, raw_id in self.idx_to_label.items():
                cid = int(raw_id)
                self.idx_to_class_id[i] = cid
                self.class_id_to_idx[cid] = i

    def __len__(self):
        return len(self.classes)

    def __contains__(self, label):
        return str(label) in self.label_to_idx

    def encode(self, label) -> int:
        return self.label_to_idx[str(label)]

    def decode(self, idx: int) -> str:
        return self.idx_to_label[int(idx)]

    def decode_class_id(self, idx: int):
        return self.idx_to_class_id.get(int(idx))

    def decode_class_name(self, idx: int):
        i = int(idx)
        if self.task == dc.CLASS_NAME_COL:
            return self.idx_to_label[i]
        cid = self.idx_to_class_id.get(i)
        return self.class_id_to_name.get(cid) if cid is not None else None

    def encode_rows(self, rows) -> list:
        return [self.encode(r[self.task]) for r in rows]

    def to_dict(self) -> dict:
        return {
            "task": self.task,
            "classes": self.classes,
            "class_name_to_id": self.class_name_to_id,
            "class_id_to_name": {str(k): v for k, v in self.class_id_to_name.items()},
        }

    @classmethod
    def from_dict(cls, data: dict) -> "LabelMapper":
        return cls(
            task=data["task"],
            classes=data["classes"],
            class_name_to_id=data.get("class_name_to_id"),
            class_id_to_name={int(k): v for k, v in data.get("class_id_to_name", {}).items()},
        )


def build_label_map(rows, task=config.DEFAULT_CURATED_TASK) -> LabelMapper:
    """Build a deterministic, reversible LabelMapper without changing original IDs."""
    if task == dc.CLASS_ID_COL:
        classes = [str(x) for x in sorted({int(r[task]) for r in rows})]
    else:
        classes = sorted({str(r[task]) for r in rows})
    name_to_id, id_to_name = {}, {}
    for r in rows:
        name = r.get(dc.CLASS_NAME_COL)
        raw_id = r.get(dc.CLASS_ID_COL)
        if name is not None and raw_id not in (None, ""):
            cid = int(raw_id)
            if name in name_to_id and name_to_id[name] != cid:
                raise ValueError(
                    f"Conflicting class_id for {name!r}: {name_to_id[name]} vs {cid}")
            if cid in id_to_name and id_to_name[cid] != name:
                raise ValueError(
                    f"Conflicting class_name for class_id {cid}: {id_to_name[cid]!r} vs {name!r}")
            name_to_id[name] = cid
            id_to_name[cid] = name
    return LabelMapper(task, classes, name_to_id, id_to_name)


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_manifest_refs(dataset_root=None, splits=("train", "validation", "test")) -> dict:
    """Return reproducibility metadata (paths & SHA-256) for curated manifests."""
    root = dc.resolve_dataset_root(dataset_root)
    refs = {"dataset_root": str(root), "manifests": {}}
    for sp in splits:
        mp = dc.get_manifest_path(sp, root)
        refs["manifests"][sp] = {
            "relative_path": dc.MANIFEST_FILES[dc.normalize_split(sp)],
            "exists": mp.is_file(),
            "sha256": file_sha256(mp) if mp.is_file() else None,
            "size_bytes": mp.stat().st_size if mp.is_file() else None,
        }
    return refs


def save_library_manifest(path, library_rows, info=None, dataset_root=None,
                          manifest_refs=None):
    """Persist selected CKL reference library metadata (outside the dataset folder)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    compact_rows = []
    for r in library_rows:
        compact_rows.append({
            dc.PATH_COL: r.get(dc.PATH_COL, r.get("path", "")),
            dc.CLASS_NAME_COL: r.get(dc.CLASS_NAME_COL, ""),
            dc.CLASS_ID_COL: int(r[dc.CLASS_ID_COL]) if r.get(dc.CLASS_ID_COL, "") != "" else None,
            dc.SPLIT_COL: r.get(dc.SPLIT_COL, ""),
            dc.CROP_COL: r.get(dc.CROP_COL, ""),
            dc.DISEASE_COL: r.get(dc.DISEASE_COL, ""),
            dc.SOURCE_COL: r.get(dc.SOURCE_COL, ""),
            dc.DUP_GROUP_COL: r.get(dc.DUP_GROUP_COL, ""),
        })
    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_root_recorded": str(dc.resolve_dataset_root(dataset_root)),
        "info": info or {},
        "manifest_refs": manifest_refs or {},
        "rows": compact_rows,
    }
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return target


def load_library_manifest(path, dataset_root=None):
    """Load a persisted CKL reference library and re-resolve POSIX paths."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    root = dc.resolve_dataset_root(dataset_root)
    rows = []
    for r in payload["rows"]:
        item = dict(r)
        rel = item.get(dc.PATH_COL, "")
        item["path"] = dc.resolve_image_path(rel, root)
        if item.get(dc.CLASS_ID_COL) is not None:
            item[dc.CLASS_ID_COL] = str(item[dc.CLASS_ID_COL])
        rows.append(item)
    return rows, payload


def record_run_metadata(out_dir, filename, payload: dict) -> Path:
    """Write a JSON run-metadata file inside `out_dir` for reproducibility."""
    target = Path(out_dir) / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    full = {"recorded_at": datetime.now(timezone.utc).isoformat(), **payload}
    target.write_text(json.dumps(full, indent=2), encoding="utf-8")
    return target


def _check_paths_exist(rows, check_exists):
    if check_exists == "none" or not rows:
        return 0
    if check_exists == "all":
        targets = rows
    elif check_exists == "sample":
        step = max(1, len(rows) // 200)
        targets = rows[::step]
        if rows[-1] is not targets[-1]:
            targets = list(targets) + [rows[-1]]
    else:
        raise ValueError(f"Unknown check_exists={check_exists!r}. Use 'none', 'sample', or 'all'.")
    missing = [r["path"] for r in targets if not Path(r["path"]).is_file()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)}/{len(targets)} curated image paths do not exist. "
            f"First missing: {missing[0]}")
    return len(targets)


def load_curated_split(split, dataset_root=None, verify_labels=config.VERIFY_LABELS,
                       include_manual_review=True, check_exists="none",
                       sources=None):
    """Load rows from a curated Agri-Foundation-v1 split manifest (read-only).

    Never reads `original_image_path`, `split_source_path`, or quarantined files,
    and preserves original `class_name`, `class_id`, and `split` values verbatim.
    """
    canonical = dc.normalize_split(split)
    root = dc.resolve_dataset_root(dataset_root)
    manifest_path = dc.get_manifest_path(canonical, root)
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Curated manifest not found: {manifest_path}. "
            f"Set LEAFCG_DATASET_ROOT or pass --dataset-root.")

    source_filter = {s.strip() for s in sources if s.strip()} if sources else None
    rows = []
    name_to_id, id_to_name = {}, {}
    with open(manifest_path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        required = {dc.PATH_COL, dc.CLASS_NAME_COL, dc.CLASS_ID_COL, dc.SPLIT_COL}
        missing_cols = required - set(reader.fieldnames or ())
        if missing_cols:
            raise ValueError(f"Manifest {manifest_path} missing required columns: {sorted(missing_cols)}")
        for line_no, r in enumerate(reader, start=2):
            if not include_manual_review and r.get(dc.MANUAL_REVIEW_COL, "") == "YES":
                continue
            if source_filter and r.get(dc.SOURCE_COL, "") not in source_filter:
                continue
            rel_path = r[dc.PATH_COL].strip()
            cname = r[dc.CLASS_NAME_COL].strip()
            cid_raw = r[dc.CLASS_ID_COL].strip()
            row_split = r[dc.SPLIT_COL].strip()
            if verify_labels:
                if not rel_path or not cname or cid_raw == "" or not row_split:
                    raise ValueError(f"{manifest_path}:{line_no} has empty required field(s).")
                if canonical != "all" and row_split != canonical:
                    raise ValueError(
                        f"{manifest_path}:{line_no} split={row_split!r} != expected {canonical!r}.")
                parts = PurePosixPath(rel_path).parts
                if len(parts) != 4 or parts[0] != row_split or parts[1] != "images" or parts[2] != cname:
                    raise ValueError(
                        f"{manifest_path}:{line_no} path {rel_path!r} does not match "
                        f"({row_split!r}, 'images', {cname!r}, <filename>).")
                cid = int(cid_raw)
                if cname in name_to_id and name_to_id[cname] != cid:
                    raise ValueError(
                        f"Non-bijective class_id for {cname!r}: {name_to_id[cname]} vs {cid}")
                if cid in id_to_name and id_to_name[cid] != cname:
                    raise ValueError(
                        f"Non-bijective class_name for class_id {cid}: {id_to_name[cid]!r} vs {cname!r}")
                name_to_id[cname] = cid
                id_to_name[cid] = cname
            r["path"] = dc.resolve_image_path(rel_path, root)
            rows.append(r)

    _check_paths_exist(rows, check_exists)
    return rows


def select_curated_library(train_rows, task=config.DEFAULT_CURATED_TASK,
                           fraction=config.LIBRARY_FRACTION, seed=42,
                           share_singleton_groups=True):
    """Select a global duplicate-group-aware reference library strictly from `train_rows`."""
    by_class_groups = defaultdict(lambda: defaultdict(list))
    for r in train_rows:
        cls = str(r[task])
        dgid = r.get(dc.DUP_GROUP_COL, "").strip()
        gkey = f"dup:{dgid}" if dgid else f"path:{r['path']}"
        by_class_groups[cls][gkey].append(r)

    rng = random.Random(seed)
    lib_gkeys = set()
    rest_gkeys = set()
    shared_classes = []
    ordered_classes = sorted(
        by_class_groups,
        key=lambda c: (sum(len(g) for g in by_class_groups[c].values()), c),
    )
    for cls in ordered_classes:
        gmap = by_class_groups[cls]
        all_keys = sorted(gmap)
        total = sum(len(gmap[k]) for k in all_keys)
        target = max(1, round(total * fraction))

        if len(all_keys) == 1:
            lib_gkeys.add(all_keys[0])
            if share_singleton_groups:
                shared_classes.append(cls)
            continue

        already_lib = [k for k in all_keys if k in lib_gkeys]
        already_rest = [k for k in all_keys if k in rest_gkeys]
        free = [k for k in all_keys if k not in lib_gkeys and k not in rest_gkeys]
        rng.shuffle(free)

        chosen_count = sum(len(gmap[k]) for k in already_lib)
        free_left = list(free)
        while chosen_count < target and free_left:
            k = free_left[0]
            if not already_rest and len(free_left) == 1:
                break
            if chosen_count > 0 and chosen_count + len(gmap[k]) > total - 1 and not already_rest:
                free_left.pop(0)
                continue
            lib_gkeys.add(k)
            chosen_count += len(gmap[k])
            free_left.pop(0)

        has_rest = any(k not in lib_gkeys for k in all_keys)
        if not has_rest:
            if share_singleton_groups:
                shared_classes.append(cls)
        else:
            for k in all_keys:
                if k not in lib_gkeys:
                    rest_gkeys.add(k)

    shared_set = set(shared_classes)
    library, rest = [], []
    for cls in sorted(by_class_groups):
        for gkey in sorted(by_class_groups[cls]):
            rows_g = by_class_groups[cls][gkey]
            if gkey in lib_gkeys:
                library.extend(rows_g)
                if cls in shared_set:
                    rest.extend(rows_g)
            else:
                rest.extend(rows_g)

    info = {
        "task": task,
        "fraction": fraction,
        "seed": seed,
        "library_count": len(library),
        "train_rest_count": len(rest),
        "num_classes": len(by_class_groups),
        "shared_with_library_classes": sorted(shared_set),
    }
    return library, rest, info


def validate_curated_dataset(dataset_root=None, check_exists="sample") -> dict:
    """Read-only integrity check across curated train, validation, and test manifests."""
    root = dc.resolve_dataset_root(dataset_root)
    info = dc.describe_dataset_config(root)
    splits = {}
    checked_paths = 0
    for sp in ("train", "validation", "test"):
        rows = load_curated_split(sp, root, verify_labels=True, check_exists="none")
        checked_paths += _check_paths_exist(rows, check_exists)
        splits[sp] = rows

    all_rows = splits["train"] + splits["validation"] + splits["test"]
    lmap = build_label_map(all_rows, task=dc.CLASS_NAME_COL)
    tr_cls = set(r[dc.CLASS_NAME_COL] for r in splits["train"])
    va_cls = set(r[dc.CLASS_NAME_COL] for r in splits["validation"])
    te_cls = set(r[dc.CLASS_NAME_COL] for r in splits["test"])
    tr_counts = Counter(r[dc.CLASS_NAME_COL] for r in splits["train"])
    unique_cids = sorted(set(int(r[dc.CLASS_ID_COL]) for r in all_rows))
    return {
        "dataset_root": info["dataset_root"],
        "source": info["source"],
        "counts": {sp: len(splits[sp]) for sp in ("train", "validation", "test")},
        "total": len(all_rows),
        "num_classes": len(lmap),
        "class_id_min": unique_cids[0],
        "class_id_max": unique_cids[-1],
        "class_ids_contiguous": unique_cids == list(range(len(unique_cids))),
        "train_only_classes": sorted(tr_cls - (va_cls | te_cls)),
        "val_classes_not_in_train": sorted(va_cls - tr_cls),
        "test_classes_not_in_train": sorted(te_cls - tr_cls),
        "train_classes_lt_4": sorted((k, v) for k, v in tr_counts.items() if v < 4),
        "paths_checked": checked_paths,
        "bijection_ok": True,
    }


def build_dataloader(rows, mode="eval", task=config.DEFAULT_CURATED_TASK,
                     label_map=None, batch_size=32, num_workers=2,
                     sampler="default", k=4, sample_mode="sqrt",
                     max_repeats_per_image=None, seed=None,
                     shuffle=None, image_size=config.IMAGE_SIZE,
                     resize_size=None, crop_size=None,
                     mean=None, std=None, aspect_preserving=False,
                     model_name=None, local_crops=config.LOCAL_CROPS,
                     exif_transpose=config.USE_EXIF_TRANSPOSE,
                     safe_tiny=True, drop_last=False):
    """Build a Phase 6/6.1 DataLoader for eval, train, or multicrop CDA."""
    if mode == "multicrop":
        ds = MultiCrop(rows, image_size=image_size, local_crops=local_crops,
                       exif_transpose=exif_transpose, mean=mean, std=std,
                       safe_tiny=safe_tiny)
        do_shuffle = True if shuffle is None else shuffle
        return DataLoader(ds, batch_size=batch_size, shuffle=do_shuffle,
                          num_workers=num_workers, drop_last=drop_last)

    tf = build_transforms(mode, image_size=image_size, resize_size=resize_size,
                          crop_size=crop_size, mean=mean, std=std,
                          aspect_preserving=aspect_preserving, model_name=model_name)
    labels = None
    if label_map is not None:
        labels = label_map.encode_rows(rows)
    elif task and rows and task in rows[0]:
        labels = [r[task] for r in rows]
    ds = Images(rows, tf, labels=labels, exif_transpose=exif_transpose)

    if sampler == "pk":
        if label_map is None or labels is None:
            raise ValueError("sampler='pk' requires `label_map` with integer encoded labels.")
        return DataLoader(
            ds, num_workers=num_workers,
            batch_sampler=PKSampler(labels, batch_size, k=k,
                                    sample_mode=sample_mode,
                                    max_repeats_per_image=max_repeats_per_image,
                                    seed=seed),
        )
    if sampler == "weighted":
        if label_map is None or labels is None:
            raise ValueError("sampler='weighted' requires `label_map` with integer encoded labels.")
        ws = build_weighted_sampler(labels, mode="sqrt")
        return DataLoader(ds, batch_size=batch_size, sampler=ws,
                          num_workers=num_workers, drop_last=drop_last)
    if sampler != "default":
        raise ValueError(f"Unknown sampler={sampler!r}. Use 'default', 'pk', or 'weighted'.")
    do_shuffle = (mode == "train") if shuffle is None else shuffle
    return DataLoader(ds, batch_size=batch_size, shuffle=do_shuffle,
                      num_workers=num_workers, drop_last=drop_last)


@torch.no_grad()
def encode(encoder, rows, device, batch=32, workers=2,
           exif_transpose=config.USE_EXIF_TRANSPOSE, transform=None):
    """Stack of (global, weighted local, mean local) features for a list of images."""
    encoder.eval()
    parts = [[], [], []]
    tf = eval_tf if transform is None else transform
    dl = DataLoader(Images(rows, tf, exif_transpose=exif_transpose),
                    batch, num_workers=workers)
    for x, _ in dl:
        for store, value in zip(parts, encoder.embed(x.to(device))):
            store.append(value)
    return [torch.cat(p) for p in parts]
