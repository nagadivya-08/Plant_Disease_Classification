"""Build data/manifest.csv and data/library.csv from class folders.

    python prepare_manifest.py --source PlantVillage [--masks masks] \
        [--unseen "Grape___Black_rot,Peach___healthy"] [--rare-below 100]

Folders are named Plant___Disease. Severity level: healthy = 0; otherwise from
masks/<folder>/<image>.png (non-zero = lesion) over the leaf area. Without masks
it is a rough colour estimate, NOT expert ground truth.
--rare-below N sends classes with fewer than N images to the unlabeled set (CDA).
"""
import argparse
import hashlib
import random
from pathlib import Path

import cv2
import numpy as np

from leafcg.core import level_from_area, select_library, write_manifest
from leafcg.leaf import segment_leaf, segment_lesions_color

EXTS = {".jpg", ".jpeg", ".png"}


def label_level(path, disease, mask_path):
    if disease.lower() == "healthy":
        return 0
    img = cv2.imread(str(path))
    if img is None:
        return None
    leaf = segment_leaf(img)
    if mask_path is not None:
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            return None
        lesion = cv2.resize(mask, img.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0
        leaf = leaf | lesion
    else:
        lesion = segment_lesions_color(img, leaf)
    if not leaf.any():
        return None
    # A diseased leaf is at least level 1
    return max(1, level_from_area(100 * np.count_nonzero(lesion & leaf) / leaf.sum()))


def build(source, masks=None, unseen=(), rare_below=0, seed=42):
    rng, seen, rows = random.Random(seed), set(), []
    folders = sorted(d for d in Path(source).iterdir() if d.is_dir() and "___" in d.name)
    if not folders:
        raise SystemExit("No folders named Plant___Disease found.")
    missing = set(unseen) - {f.name for f in folders}
    if missing:
        raise SystemExit(f"Unknown --unseen folders: {sorted(missing)}")
    for folder in folders:
        plant, disease = [s.replace("_", " ").strip() for s in folder.name.split("___", 1)]
        items = []
        for f in sorted(folder.iterdir()):
            if f.suffix.lower() not in EXTS:
                continue
            digest = hashlib.md5(f.read_bytes()).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            mask = Path(masks) / folder.name / f"{f.stem}.png" if masks else None
            level = label_level(f, disease, mask)
            if level is not None:
                items.append({"path": str(f.resolve()), "plant": plant,
                              "disease": disease, "level": level})
        rng.shuffle(items)
        rare = folder.name not in unseen and len(items) < rare_below
        n = len(items)
        for i, row in enumerate(items):
            if folder.name in unseen:
                row["split"] = "unseen"
            elif rare:
                row.update(plant="", disease="", level="", split="unlabeled")
            else:
                row["split"] = "test" if i < 0.1 * n else "val" if i < 0.2 * n else "train"
        rows += items
        print(f"{folder.name}: {n} images")
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--masks")
    ap.add_argument("--unseen", default="")
    ap.add_argument("--rare-below", type=int, default=0)
    ap.add_argument("--out", default="data")
    a = ap.parse_args()
    rows = build(a.source, a.masks, [u for u in a.unseen.split(",") if u], a.rare_below)
    library, rest = select_library([r for r in rows if r["split"] == "train"])
    # Unseen classes: a few reference images (never trained or tested on)
    references, queries = select_library([r for r in rows if r["split"] == "unseen"])
    write_manifest(Path(a.out) / "library.csv", library)
    write_manifest(Path(a.out) / "library_unseen.csv", references)
    write_manifest(Path(a.out) / "manifest.csv",
                   rest + queries + [r for r in rows if r["split"] not in ("train", "unseen")])
    print(f"library={len(library)} train={len(rest)}")
    if not a.masks:
        print("WARNING: severity levels are colour estimates. Check them before reporting results.")
