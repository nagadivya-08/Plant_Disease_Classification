"""Accuracy and TPR per task, plus 'All' (when multiple tasks are evaluated).

Curated Agri-Foundation-v1 (default):
    python evaluate.py --split validation --calibrate
    python evaluate.py --split test

Legacy manifest mode:
    python evaluate.py --no-curated --split val --calibrate
    python evaluate.py --no-curated --split unseen
"""
import argparse
import json
from pathlib import Path

import numpy as np

from leafcg import config, dataset_config as dc
from leafcg.core import read_manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--use-curated", dest="use_curated", action="store_true", default=True)
    ap.add_argument("--no-curated", dest="use_curated", action="store_false")
    ap.add_argument("--dataset-root", default=None,
                    help="Curated dataset root (overrides LEAFCG_DATASET_ROOT)")
    ap.add_argument("--tasks", default="",
                    help="Comma-separated tasks (default: class_name in curated mode; plant,disease,level in legacy mode)")
    ap.add_argument("--library-fraction", type=float, default=config.LIBRARY_FRACTION)
    ap.add_argument("--library-ref", default=None,
                    help="Path to persisted CKL library JSON (e.g. outputs/class_name_library.json)")
    ap.add_argument("--manifest", default="data/manifest.csv",
                    help="Legacy manifest path (used only with --no-curated)")
    ap.add_argument("--library", default="data/library.csv",
                    help="Legacy library path (used only with --no-curated)")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--suffix")
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--calibrate", action="store_true")
    a = ap.parse_args()

    from sklearn.metrics import accuracy_score, recall_score

    from leafcg.core import mlc_score
    from leafcg.data import encode, load_curated_split
    from leafcg.predictor import Predictor

    if a.use_curated:
        tasks = tuple(t.strip() for t in a.tasks.split(",") if t.strip()) or (config.DEFAULT_CURATED_TASK,)
        bad = [t for t in tasks if t not in config.CURATED_TASKS]
        if bad:
            raise SystemExit(
                f"Unsupported task(s) for curated mode: {bad} "
                f"(severity grading is excluded; allowed: {config.CURATED_TASKS})")
        root = dc.resolve_dataset_root(a.dataset_root)
        canonical = dc.normalize_split(a.split)
        rows = load_curated_split(canonical, root, verify_labels=config.VERIFY_LABELS)
        p = Predictor(out=a.out, suffix=a.suffix, fraction=a.library_fraction * a.fraction,
                      tasks=tasks, dataset_source="curated", dataset_root=root,
                      library_ref=a.library_ref)
        out_split = canonical
    else:
        tasks = tuple(t.strip() for t in a.tasks.split(",") if t.strip()) or config.TASKS
        extra = Path(a.library).with_name("library_unseen.csv") if a.split == "unseen" else None
        p = Predictor(out=a.out, library=a.library, suffix=a.suffix,
                      fraction=a.fraction, extra=extra, tasks=tasks, dataset_source="legacy")
        rows = read_manifest(a.manifest, a.split)
        out_split = a.split

    if not rows:
        raise SystemExit(f"No rows with split '{a.split}'")

    correct, thresholds, report = [], {}, {}
    for task, (enc, alpha, lib_g, lib_m) in p.models.items():
        g, q, _ = encode(enc, rows, p.device)
        score, idx = mlc_score(g, q, lib_g, lib_m, alpha).max(1)
        score = score.cpu().numpy()
        pred = [str(p.library[i][task]) for i in idx.tolist()]
        true = [str(r[task]) for r in rows]
        hit = np.array([x == y for x, y in zip(pred, true)])
        correct.append(hit)
        known = {str(r[task]) for r in p.library}
        true_set = set(true)
        report[task] = {
            "accuracy": accuracy_score(true, pred),
            "macro_TPR": recall_score(true, pred, labels=sorted(true_set),
                                      average="macro", zero_division=0),
            "labels_missing_from_library": sorted(true_set - known),
            "library_labels_absent_from_split": sorted(known - true_set),
        }
        if p.thresholds and task in p.thresholds:
            report[task]["flagged_unknown"] = float((score < p.thresholds[task]).mean())
        if a.calibrate and hit.any():
            thresholds[task] = float(np.percentile(score[hit], 5))
    report["All_accuracy"] = float(np.logical_and.reduce(correct).mean())
    text = json.dumps(report, indent=2)
    print(text)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / f"eval_{out_split}.json").write_text(text, encoding="utf-8")
    if a.calibrate:
        (Path(a.out) / "thresholds.json").write_text(json.dumps(thresholds, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
