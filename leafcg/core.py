"""Parts that need only NumPy: grading, manifest I/O, library sampling, similarity."""
import csv
import random
from collections import defaultdict
from pathlib import Path

FIELDS = ["path", "plant", "disease", "level", "split"]


def level_from_area(percent: float) -> int:
    """Paper's standard: 0: M=0, 1: 0<M<=10, 2: 10<M<=40, 3: M>40 (percent of leaf)."""
    if percent <= 0:
        return 0
    if percent <= 10:
        return 1
    if percent <= 40:
        return 2
    return 3


def read_manifest(path, split=None):
    base = Path(path).resolve().parent
    with open(path, newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if split is None or r["split"] == split]
    for r in rows:
        r["path"] = str(base / r["path"])   # absolute paths stay unchanged
    return rows


def write_manifest(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def select_library(rows, fraction=0.05, seed=42):
    """About `fraction` of every plant-disease-level group (at least one image).

    Returns (library, remaining). Library images are not used for optimisation.
    """
    groups = defaultdict(list)
    for r in rows:
        groups[(r["plant"], r["disease"], r["level"])].append(r)
    rng, library, rest = random.Random(seed), [], []
    for key in sorted(groups):
        items = groups[key][:]
        rng.shuffle(items)
        n = max(1, round(len(items) * fraction))
        library += items[:n]
        rest += items[n:]
    return library, rest


def mlc_score(g_q, q_local, g_lib, m_lib, alpha):
    """Algorithm 1: s = alpha*s_global + (1-alpha)*s_local for every query/library pair.

    g: L2-normalised CLS vectors. q_local: sum_i w_i*z_i (normalised patches).
    m_lib: mean of the library image's normalised patches. The double sum
    sum_i sum_j w_i cos(z_i, z_j)/M equals q_local . m_lib, so no patch-pair
    loop is needed. Works with NumPy arrays and torch tensors.
    """
    return alpha * (g_q @ g_lib.T) + (1 - alpha) * (q_local @ m_lib.T)
