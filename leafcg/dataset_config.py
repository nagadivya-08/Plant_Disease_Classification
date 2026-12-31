"""Centralized, configurable dataset paths for Agri-Foundation-v1 (curated).

Resolution order for the dataset root:
1. Explicit argument / CLI flag (`--dataset-root`)
2. Environment variable `LEAFCG_DATASET_ROOT`
3. Environment variable `AGRI_DATASET_ROOT`
4. Default Kaggle path (`/kaggle/input/agri-foundation-v1-curated`) when running on Kaggle
   or when that path exists and the Windows default does not
5. Default Windows path (`E:\\Datasets\\agri_foundation_v1_curated`)
"""
import os
from pathlib import Path, PurePosixPath

DEFAULT_WINDOWS_ROOT = Path(r"E:\Datasets\agri_foundation_v1_curated")
DEFAULT_KAGGLE_ROOT = Path("/kaggle/input/agri-foundation-v1-curated")
ENV_VARS = ("LEAFCG_DATASET_ROOT", "AGRI_DATASET_ROOT")

MANIFEST_FILES = {
    "train": "train/train.csv",
    "validation": "validation/validation.csv",
    "test": "test/test.csv",
    "all": "manifests/all_images_curated.csv",
}
SPLIT_ALIASES = {"val": "validation"}

# Curated CSV column names (30-column Phase 5.1 schema)
PATH_COL = "image_path"
FILENAME_COL = "image_filename"
CLASS_NAME_COL = "class_name"
CLASS_ID_COL = "class_id"
SPLIT_COL = "split"
CROP_COL = "crop"
DISEASE_COL = "disease"
SOURCE_COL = "source_dataset"
DUP_GROUP_COL = "duplicate_group_id"
DUP_SIZE_COL = "duplicate_group_size"
MANUAL_REVIEW_COL = "is_manual_review_flagged"
MANUAL_REVIEW_FLAGS_COL = "manual_review_flags"
QUALITY_FLAGS_COL = "quality_flags"
EXIF_ORIENT_COL = "exif_orientation"

# Known curated dataset facts (for validation/reporting only; never used to drop or alter data)
TRAIN_ONLY_CLASSES = (
    "broccoli_broccoli_ring_spot",
    "cabbage_cabbage_black_rot_bing_-_copy",
    "carrot_cavity_spot",
)


def is_kaggle_env() -> bool:
    return bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or os.environ.get("KAGGLE_URL_BASE"))


def normalize_split(split: str) -> str:
    key = str(split).strip().lower()
    key = SPLIT_ALIASES.get(key, key)
    if key not in MANIFEST_FILES:
        valid = ", ".join(sorted(list(MANIFEST_FILES) + list(SPLIT_ALIASES)))
        raise ValueError(f"Unknown split {split!r}. Valid values: {valid}")
    return key


def resolve_dataset_root(override=None) -> Path:
    if override is not None and str(override).strip():
        return Path(override)
    for var in ENV_VARS:
        val = os.environ.get(var)
        if val and val.strip():
            return Path(val.strip())
    if is_kaggle_env() or (DEFAULT_KAGGLE_ROOT.exists() and not DEFAULT_WINDOWS_ROOT.exists()):
        return DEFAULT_KAGGLE_ROOT
    return DEFAULT_WINDOWS_ROOT


def _resolve_source(override=None) -> str:
    if override is not None and str(override).strip():
        return "override"
    for var in ENV_VARS:
        if os.environ.get(var, "").strip():
            return f"env:{var}"
    if is_kaggle_env() or (DEFAULT_KAGGLE_ROOT.exists() and not DEFAULT_WINDOWS_ROOT.exists()):
        return "kaggle_default"
    return "windows_default"


def get_manifest_path(split: str, dataset_root=None) -> Path:
    root = resolve_dataset_root(dataset_root)
    return root / PurePosixPath(MANIFEST_FILES[normalize_split(split)])


def resolve_image_path(rel_or_abs_path, dataset_root=None) -> str:
    """Resolve a curated POSIX relative `image_path` against `dataset_root`.

    Absolute paths are preserved unchanged.
    """
    raw = str(rel_or_abs_path)
    p = Path(raw)
    if p.is_absolute():
        return str(p)
    root = resolve_dataset_root(dataset_root)
    return str(root.joinpath(*PurePosixPath(raw).parts))


def describe_dataset_config(dataset_root=None) -> dict:
    root = resolve_dataset_root(dataset_root)
    manifests = {}
    for split, rel in MANIFEST_FILES.items():
        mp = root.joinpath(*PurePosixPath(rel).parts)
        manifests[split] = {"path": str(mp), "exists": mp.is_file()}
    return {
        "dataset_root": str(root),
        "root_exists": root.is_dir(),
        "source": _resolve_source(dataset_root),
        "path_column": PATH_COL,
        "manifests": manifests,
    }
