"""Teach a new category without retraining.

    python add_to_library.py --images folder --plant Lentil --disease Virus --level 2
"""
import argparse
from pathlib import Path

from leafcg.core import read_manifest, write_manifest


def add(library, folder, plant, disease, level):
    rows = read_manifest(library)
    have = {r["path"] for r in rows}
    new = [{"path": str(f.resolve()), "plant": plant, "disease": disease,
            "level": level, "split": "train"}
           for f in sorted(Path(folder).iterdir())
           if f.suffix.lower() in {".jpg", ".jpeg", ".png"} and str(f.resolve()) not in have]
    write_manifest(library, rows + new)
    return len(new)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--plant", required=True)
    ap.add_argument("--disease", required=True)
    ap.add_argument("--level", required=True, type=int, choices=[0, 1, 2, 3])
    ap.add_argument("--library", default="data/library.csv")
    a = ap.parse_args()
    print("Added", add(a.library, a.images, a.plant, a.disease, a.level), "images. Restart the app.")
