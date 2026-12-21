"""
Phase 1.5 — Controlled, Group-Aware Dataset Splitting Pipeline.

Reads validated manifests from backend/datasets/manifests/ and original dataset
paths from backend/config/dataset_config.py (strictly read-only on raw datasets
and Phase 1.4 manifests).

Writes all outputs under: backend/datasets/manifests/phase1_5/
Deterministic and rerunnable with fixed seed.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "backend" / "config"))
import dataset_config as dc  # noqa: E402

# ---------------------------------------------------------------------------
# Reproducibility Configuration
# ---------------------------------------------------------------------------
SEED = 42
TARGET_RATIOS = {
    "train": 0.70,
    "validation": 0.15,
    "internal_test": 0.15,
}
EXPERIMENTAL_THRESHOLDS = (64, 128, 192)
SPLITS = ("train", "validation", "internal_test")

MANIFEST_DIR = dc.CLASSIFICATION_MANIFEST_DIR
OUT_DIR = MANIFEST_DIR / "phase1_5"


def md5_file(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path: Path, rows: List[dict], fieldnames: List[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def assign_groups_to_splits(
    groups: List[Tuple[str, int]],
    ratios: Dict[str, float],
    rng: random.Random,
) -> Tuple[Dict[str, str], str]:
    """
    Deterministically assign (group_id, group_size) items to train/validation/internal_test.
    Guarantees every group stays intact inside one split.
    Returns (mapping group_id -> split, note).
    """
    g_list = list(groups)
    g_list.sort(key=lambda x: x[0])
    rng.shuffle(g_list)
    n = len(g_list)
    assignment: Dict[str, str] = {}

    if n == 0:
        return assignment, "empty"
    if n == 1:
        assignment[g_list[0][0]] = "train"
        return assignment, "single_group_train_only"
    if n == 2:
        # Larger group to train, smaller to validation (deterministic tie-break)
        pair = sorted(g_list, key=lambda x: (-x[1], x[0]))
        assignment[pair[0][0]] = "train"
        assignment[pair[1][0]] = "validation"
        return assignment, "two_groups_train_and_validation_only"

    total = sum(sz for _, sz in g_list)
    targets = {s: ratios[s] * total for s in SPLITS}
    counts = {s: 0 for s in SPLITS}

    # Ensure each split gets at least 1 group; seed val/test with smallest available groups first
    # so train retains the bulk of images on low-count classes.
    by_size_asc = sorted(g_list, key=lambda x: (x[1], x[0]))
    seeded_ids = set()
    for sp in ("validation", "internal_test", "train"):
        chosen = next(item for item in by_size_asc if item[0] not in seeded_ids)
        assignment[chosen[0]] = sp
        counts[sp] += chosen[1]
        seeded_ids.add(chosen[0])

    # Assign remaining groups largest-first using relative deficit score
    remaining = [item for item in g_list if item[0] not in seeded_ids]
    remaining.sort(key=lambda x: (-x[1], x[0]))
    for gid, sz in remaining:
        best_sp = max(
            SPLITS,
            key=lambda s: ((targets[s] - counts[s]) / max(targets[s], 1.0), 1 if s == "train" else 0),
        )
        assignment[gid] = best_sp
        counts[best_sp] += sz

    return assignment, "stratified_group_70_15_15"


def run_agri_splitting(rng: random.Random):
    print("[Stage 2-3] Loading Agri-Foundation metadata & validated manifests...", flush=True)
    with open(MANIFEST_DIR / "canonical_label_map_proposed.csv", encoding="utf-8", newline="") as f:
        can_map = {r["original_class"]: r for r in csv.DictReader(f)}

    with open(MANIFEST_DIR / "duplicate_groups.csv", encoding="utf-8", newline="") as f:
        dg_by_path = {}
        for r in csv.DictReader(f):
            dg_by_path[r["release_path"]] = r

    with open(MANIFEST_DIR / "tomatoleaf_conflicts.csv", encoding="utf-8", newline="") as f:
        tl_by_path = {}
        for r in csv.DictReader(f):
            tl_by_path[r["release_path"]] = r

    with open(MANIFEST_DIR / "dataset_source_roles.csv", encoding="utf-8", newline="") as f:
        source_roles = {r["source_id"]: r for r in csv.DictReader(f)}

    eligible_records = []
    held_or_excluded = []
    external_plantdoc = []

    meta_path = dc.AGRI_DATASET_PATH / "metadata.csv"
    singleton_counter = 0

    with open(meta_path, "r", encoding="utf-8", errors="replace", newline="") as f:
        for row in csv.DictReader(f):
            rp = row["release_path"]
            src = row["source"]
            orig_cls = row["label"]
            cm = can_map[orig_cls]
            eff_lbl = cm["effective_label"]
            crop = cm["crop"]
            disease = cm["disease"]
            incl = cm["included_in_disease_classification"]
            label_status = cm["label_status"]
            decision = cm["decision"]
            unresolved_lbl = cm["unresolved"]

            # 1. Exclude crop-only classes (18 classes, 4,838 rows)
            if incl != "yes":
                held_or_excluded.append({
                    "release_path": rp,
                    "source": src,
                    "original_class": orig_cls,
                    "effective_label": eff_lbl,
                    "crop": crop,
                    "disease": disease,
                    "group_id": f"EXCL_CROPONLY_{orig_cls}",
                    "exclusion_reason": "crop_only_no_disease",
                    "original_path": row["path"],
                })
                continue

            # 2. Hold conflicting TomatoLeaf stems (183 stems, 765 rows)
            if src == "tomatoleaf":
                tl = tl_by_path[rp]
                if tl["status"] == "hold_conflicting_labels":
                    held_or_excluded.append({
                        "release_path": rp,
                        "source": src,
                        "original_class": orig_cls,
                        "effective_label": eff_lbl,
                        "crop": crop,
                        "disease": disease,
                        "group_id": tl["tomatoleaf_group_id"],
                        "exclusion_reason": "tomatoleaf_conflicting_camera_stem",
                        "original_path": row["path"],
                    })
                    continue

            # 3. Isolate PlantDoc external domain-shift evaluation (never in train/val/internal_test)
            if src == "plantdoc":
                singleton_counter += 1
                external_plantdoc.append({
                    "split": "external_eval_plantdoc",
                    "release_path": rp,
                    "source": src,
                    "original_class": orig_cls,
                    "effective_label": eff_lbl,
                    "crop": crop,
                    "disease": disease,
                    "label_status": label_status,
                    "label_decision": decision,
                    "unresolved_label_review": unresolved_lbl,
                    "duplicate_group_id": f"EXT_PD_{singleton_counter:06d}",
                    "group_size": 1,
                    "duplicate_check_scope": "external_domain_shift_eval_only",
                    "original_path": row["path"],
                })
                continue

            # 4. Eligible for internal 70/15/15 group-aware split
            if rp in dg_by_path:
                dg = dg_by_path[rp]
                gid = dg["duplicate_group_id"]
                gsize = int(dg["group_size"])
                dup_scope = "d4_verified_pv_npd"
            elif src == "tomatoleaf":
                tl = tl_by_path[rp]
                gid = tl["tomatoleaf_group_id"]
                gsize = int(tl["group_image_count"])
                dup_scope = "camera_stem_grouped_tomatoleaf"
            else:
                singleton_counter += 1
                gid = f"SG_{src.upper()}_{singleton_counter:06d}"
                gsize = 1
                dup_scope = "unscanned_auxiliary_source_singleton"

            eligible_records.append({
                "release_path": rp,
                "source": src,
                "original_class": orig_cls,
                "effective_label": eff_lbl,
                "crop": crop,
                "disease": disease,
                "label_status": label_status,
                "label_decision": decision,
                "unresolved_label_review": unresolved_lbl,
                "duplicate_group_id": gid,
                "group_size": gsize,
                "duplicate_check_scope": dup_scope,
                "original_path": row["path"],
            })

    # Verify group IDs never span multiple effective_labels
    grp_lbls = defaultdict(set)
    grp_members = defaultdict(list)
    for rec in eligible_records:
        grp_lbls[rec["duplicate_group_id"]].add(rec["effective_label"])
        grp_members[rec["duplicate_group_id"]].append(rec)

    bad_multi_lbl = {g: ls for g, ls in grp_lbls.items() if len(ls) > 1}
    if bad_multi_lbl:
        raise RuntimeError(f"Group ID spans multiple effective_labels: {list(bad_multi_lbl.items())[:5]}")

    # Build per-class list of (group_id, actual_group_size)
    class_groups: Dict[str, List[Tuple[str, int]]] = defaultdict(list)
    for gid, members in grp_members.items():
        eff = members[0]["effective_label"]
        class_groups[eff].append((gid, len(members)))

    gid_to_split: Dict[str, str] = {}
    class_split_notes: Dict[str, str] = {}
    for eff_lbl in sorted(class_groups.keys()):
        g_map, note = assign_groups_to_splits(class_groups[eff_lbl], TARGET_RATIOS, rng)
        gid_to_split.update(g_map)
        class_split_notes[eff_lbl] = note

    split_buckets: Dict[str, List[dict]] = {s: [] for s in SPLITS}
    for rec in eligible_records:
        sp = gid_to_split[rec["duplicate_group_id"]]
        out_rec = {"split": sp, **rec}
        split_buckets[sp].append(out_rec)

    # Sort deterministically
    for sp in SPLITS:
        split_buckets[sp].sort(key=lambda r: (r["effective_label"], r["duplicate_group_id"], r["release_path"]))
    external_plantdoc.sort(key=lambda r: (r["effective_label"], r["release_path"]))
    held_or_excluded.sort(key=lambda r: (r["exclusion_reason"], r["original_class"], r["release_path"]))

    # Write classification manifests
    cls_fields = [
        "split", "release_path", "source", "original_class", "effective_label",
        "crop", "disease", "label_status", "label_decision", "unresolved_label_review",
        "duplicate_group_id", "group_size", "duplicate_check_scope", "original_path",
    ]
    write_csv(OUT_DIR / "classification_train.csv", split_buckets["train"], cls_fields)
    write_csv(OUT_DIR / "classification_validation.csv", split_buckets["validation"], cls_fields)
    write_csv(OUT_DIR / "classification_internal_test.csv", split_buckets["internal_test"], cls_fields)
    write_csv(OUT_DIR / "classification_external_eval_plantdoc.csv", external_plantdoc, cls_fields)
    write_csv(OUT_DIR / "classification_excluded_and_held.csv", held_or_excluded)

    print(
        f"  Agri splits written: train={len(split_buckets['train']):,}, "
        f"val={len(split_buckets['validation']):,}, "
        f"test={len(split_buckets['internal_test']):,}, "
        f"external_plantdoc={len(external_plantdoc):,}, "
        f"excluded_or_held={len(held_or_excluded):,}",
        flush=True,
    )
    return split_buckets, external_plantdoc, held_or_excluded, class_split_notes


def run_plantseg_splitting(rng: random.Random):
    print("[Stage 4] Loading PlantSeg eligibility & creating MD5-grouped splits...", flush=True)
    with open(MANIFEST_DIR / "plantseg_eligibility.csv", encoding="utf-8", newline="") as f:
        ps_rows = list(csv.DictReader(f))

    held = []
    eligible = []
    for r in ps_rows:
        is_held = (
            r["disease_seg_eligibility"].startswith("hold_")
            or r["leaf_seg_eligibility"].startswith("hold_")
        )
        if is_held:
            held.append(r)
        else:
            eligible.append(r)

    # Group eligible records by image_md5 so cross-task shared beet images stay in the SAME split!
    md5_tasks: Dict[str, set] = defaultdict(set)
    md5_species: Dict[str, set] = defaultdict(set)
    md5_rows: Dict[str, List[dict]] = defaultdict(list)
    for r in eligible:
        h = r["image_md5"]
        md5_tasks[h].add(r["task"])
        md5_species[h].add(r["species"])
        md5_rows[h].append(r)

    # Build strata: (species, task_combo)
    strata: Dict[str, List[Tuple[str, int]]] = defaultdict(list)
    for h, rows_h in md5_rows.items():
        sp = next(iter(md5_species[h]))
        tcombo = "paired" if len(md5_tasks[h]) > 1 else next(iter(md5_tasks[h]))
        strata[f"{sp}__{tcombo}"].append((h, 1))

    md5_to_split: Dict[str, str] = {}
    strata_summary = {}
    for skey in sorted(strata.keys()):
        g_map, note = assign_groups_to_splits(strata[skey], TARGET_RATIOS, rng)
        md5_to_split.update(g_map)
        strata_summary[skey] = {
            "unique_md5": len(strata[skey]),
            "counts": dict(Counter(g_map.values())),
            "note": note,
        }

    # Separate leaf & disease manifests (original grayscale masks ONLY)
    leaf_splits: Dict[str, List[dict]] = {s: [] for s in SPLITS}
    dis_splits: Dict[str, List[dict]] = {s: [] for s in SPLITS}

    for r in eligible:
        sp = md5_to_split[r["image_md5"]]
        base = {
            "split": sp,
            "species": r["species"],
            "task": r["task"],
            "image_stem": r["image_stem"],
            "image_rel_path": r["image_rel_path"],
            "original_mask_rel_path": r["original_mask_rel_path"],
            "mask_type": "original_grayscale",
            "image_md5": r["image_md5"],
            "exif_orientation": r["exif_orientation"],
            "exif_transpose_required": r["exif_transpose_required"],
            "raw_img_size": r["raw_img_size"],
            "transposed_img_size": r["transposed_img_size"],
            "mask_size": r["mask_size"],
            "eligibility": r["leaf_seg_eligibility"] if r["task"] == "leaves_segmentation" else r["disease_seg_eligibility"],
            "paired_counterpart_stem": r["paired_counterpart_stem"],
            "paired_severity_eval_eligible": r["paired_severity_eval_eligible"],
            "duplicate_or_ambiguous_status": r["duplicate_or_ambiguous_status"],
            "threshold_finalized": "no",
        }
        if r["task"] == "leaves_segmentation":
            leaf_splits[sp].append(base)
        else:
            dis_splits[sp].append(base)

    # Sort deterministically and write original grayscale split manifests
    for sp in SPLITS:
        leaf_splits[sp].sort(key=lambda x: (x["species"], x["image_stem"]))
        dis_splits[sp].sort(key=lambda x: (x["species"], x["image_stem"]))
        write_csv(OUT_DIR / f"plantseg_leaf_seg_{sp}.csv", leaf_splits[sp])
        write_csv(OUT_DIR / f"plantseg_disease_seg_{sp}.csv", dis_splits[sp])

    # Write candidate experimental binary-mask manifests (thresholds 64, 128, 192) separately
    ps_lookup = {(r["species"], r["task"], r["image_stem"]): r for r in eligible}
    for thr in EXPERIMENTAL_THRESHOLDS:
        for task_short, splits_dict in (("leaf_seg", leaf_splits), ("disease_seg", dis_splits)):
            for sp in SPLITS:
                thr_rows = []
                for row in splits_dict[sp]:
                    src_r = ps_lookup[(row["species"], row["task"], row["image_stem"])]
                    thr_rows.append({
                        "split": sp,
                        "species": row["species"],
                        "task": row["task"],
                        "image_stem": row["image_stem"],
                        "image_rel_path": row["image_rel_path"],
                        "experimental_mask_rel_path": src_r[f"exp_mask_thr_{thr}"],
                        "original_mask_rel_path_ref": src_r["original_mask_rel_path"],
                        "mask_type": f"experimental_binary_thr_{thr}",
                        "threshold": thr,
                        "fg_pct": src_r[f"fg_pct_thr_{thr}"],
                        "image_md5": row["image_md5"],
                        "exif_transpose_required": row["exif_transpose_required"],
                        "transposed_img_size": row["transposed_img_size"],
                        "mask_size": row["mask_size"],
                        "threshold_finalized": "no",
                    })
                write_csv(OUT_DIR / f"plantseg_{task_short}_thr_{thr}_{sp}.csv", thr_rows)

    # Write held-out PlantSeg records
    write_csv(OUT_DIR / "plantseg_held_out.csv", held)

    # Write severity estimation readiness manifest (candidate single-leaf beet pairs ONLY; NO severity labels computed!)
    sev_candidates = []
    leaf_by_md5 = {r["image_md5"]: r for r in eligible if r["task"] == "leaves_segmentation"}
    for r in eligible:
        if r["task"] == "disease_segmentation" and r["paired_severity_eval_eligible"] in (
            "candidate_single_leaf_verify_visual",
            "conditional_after_visual_review_sick_39_only",
        ):
            lr = leaf_by_md5[r["image_md5"]]
            sev_candidates.append({
                "split": md5_to_split[r["image_md5"]],
                "species": r["species"],
                "image_md5": r["image_md5"],
                "leaf_stem": lr["image_stem"],
                "disease_stem": r["image_stem"],
                "leaf_image_rel_path": lr["image_rel_path"],
                "leaf_original_mask_rel_path": lr["original_mask_rel_path"],
                "disease_original_mask_rel_path": r["original_mask_rel_path"],
                "exif_transpose_required": r["exif_transpose_required"],
                "severity_eval_status": r["paired_severity_eval_eligible"],
                "severity_formula": "(Disease-affected leaf pixels / Total leaf pixels) * 100",
                "severity_pct_final": "",
                "severity_grade_final": "",
                "threshold_finalized": "no",
                "notes": "Pending visual verification and approved mask threshold; no severity grade assigned.",
            })
    sev_candidates.sort(key=lambda x: (x["split"], x["leaf_stem"]))
    write_csv(OUT_DIR / "plantseg_severity_candidates.csv", sev_candidates)

    print(
        f"  PlantSeg leaf splits: "
        f"train={len(leaf_splits['train'])}, val={len(leaf_splits['validation'])}, test={len(leaf_splits['internal_test'])} | "
        f"disease splits: "
        f"train={len(dis_splits['train'])}, val={len(dis_splits['validation'])}, test={len(dis_splits['internal_test'])} | "
        f"held={len(held)}, severity_candidates={len(sev_candidates)}",
        flush=True,
    )
    return leaf_splits, dis_splits, held, sev_candidates, strata_summary


def run_leakage_and_integrity_checks(
    split_buckets: Dict[str, List[dict]],
    external_plantdoc: List[dict],
    held_or_excluded: List[dict],
    leaf_splits: Dict[str, List[dict]],
    dis_splits: Dict[str, List[dict]],
    ps_held: List[dict],
):
    print("[Stage 5] Running leakage and integrity checks...", flush=True)
    dup_leak_rows = []
    hash_leak_rows = []

    # 1. Agri duplicate_group_id leakage across train/val/test (+ external_plantdoc)
    all_agri_named = {
        "train": split_buckets["train"],
        "validation": split_buckets["validation"],
        "internal_test": split_buckets["internal_test"],
        "external_eval_plantdoc": external_plantdoc,
        "excluded_and_held": held_or_excluded,
    }
    split_names = list(all_agri_named.keys())
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            a, b = split_names[i], split_names[j]
            key_a = "duplicate_group_id" if a != "excluded_and_held" else "group_id"
            key_b = "duplicate_group_id" if b != "excluded_and_held" else "group_id"
            ga = {r[key_a] for r in all_agri_named[a]}
            gb = {r[key_b] for r in all_agri_named[b]}
            inter_g = ga & gb
            pa = {r["release_path"] for r in all_agri_named[a]}
            pb = {r["release_path"] for r in all_agri_named[b]}
            inter_p = pa & pb
            dup_leak_rows.append({
                "dataset": "agri_foundation_v1",
                "split_a": a,
                "split_b": b,
                "groups_a": len(ga),
                "groups_b": len(gb),
                "overlapping_group_ids": len(inter_g),
                "overlapping_release_paths": len(inter_p),
                "status": "PASS" if (len(inter_g) == 0 and len(inter_p) == 0) else "FAIL",
            })

    # 2. Agri cross-split exact byte-size + MD5 check (exact mathematical detection of byte-identical leakage!)
    print("  Checking Agri cross-split byte-size + MD5 leakage (136,649 eligible + 2,499 plantdoc)...", flush=True)
    size_to_split_paths: Dict[int, List[Tuple[str, str]]] = defaultdict(list)
    missing_agri_files = 0
    for sp_name in ("train", "validation", "internal_test", "external_eval_plantdoc"):
        for r in all_agri_named[sp_name]:
            fp = dc.AGRI_DATASET_PATH / r["release_path"]
            try:
                sz = fp.stat().st_size
                size_to_split_paths[sz].append((sp_name, r["release_path"]))
            except OSError:
                missing_agri_files += 1

    # Only hash files whose byte size appears in >= 2 different splits
    cross_split_cand = []
    for sz, items in size_to_split_paths.items():
        if len({sp for sp, _ in items}) > 1:
            cross_split_cand.extend(items)
    print(f"  Agri cross-split size-collision candidates to MD5-hash: {len(cross_split_cand):,}", flush=True)

    # Cap safety check: compute MD5 in parallel
    def hash_item(it):
        sp_n, rp = it
        return (sp_n, rp, md5_file(dc.AGRI_DATASET_PATH / rp))

    md5_to_splits: Dict[str, set] = defaultdict(set)
    md5_to_paths: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    with ThreadPoolExecutor(max_workers=8) as ex:
        for sp_n, rp, h in ex.map(hash_item, cross_split_cand):
            md5_to_splits[h].add(sp_n)
            md5_to_paths[h].append((sp_n, rp))

    agri_md5_leaks_by_pair = Counter()
    agri_md5_leak_samples = []
    for h, sps in md5_to_splits.items():
        if len(sps) > 1:
            sl = sorted(sps)
            for i in range(len(sl)):
                for j in range(i + 1, len(sl)):
                    agri_md5_leaks_by_pair[(sl[i], sl[j])] += 1
            if len(agri_md5_leak_samples) < 20:
                agri_md5_leak_samples.append({"md5": h, "splits": sl, "paths": md5_to_paths[h][:4]})

    for i, a in enumerate(("train", "validation", "internal_test", "external_eval_plantdoc")):
        for b in ("train", "validation", "internal_test", "external_eval_plantdoc")[i + 1:]:
            ov = agri_md5_leaks_by_pair.get((a, b), 0)
            hash_leak_rows.append({
                "dataset": "agri_foundation_v1",
                "scope": "cross_split_exact_md5_via_size_collision",
                "split_a": a,
                "split_b": b,
                "overlapping_md5": ov,
                "status": "PASS" if ov == 0 else "WARN_UNSCANNED_AUX_SOURCE_DUP",
            })

    # 3. PlantSeg MD5 leakage (within leaf, within disease, AND cross-task leaf vs disease!)
    ps_named = {
        "leaf_train": leaf_splits["train"],
        "leaf_validation": leaf_splits["validation"],
        "leaf_internal_test": leaf_splits["internal_test"],
        "disease_train": dis_splits["train"],
        "disease_validation": dis_splits["validation"],
        "disease_internal_test": dis_splits["internal_test"],
        "held_out": ps_held,
    }
    ps_pairs = [
        ("leaf_train", "leaf_validation", "same_task"),
        ("leaf_train", "leaf_internal_test", "same_task"),
        ("leaf_validation", "leaf_internal_test", "same_task"),
        ("disease_train", "disease_validation", "same_task"),
        ("disease_train", "disease_internal_test", "same_task"),
        ("disease_validation", "disease_internal_test", "same_task"),
        ("leaf_train", "disease_validation", "cross_task"),
        ("leaf_train", "disease_internal_test", "cross_task"),
        ("leaf_validation", "disease_train", "cross_task"),
        ("leaf_validation", "disease_internal_test", "cross_task"),
        ("leaf_internal_test", "disease_train", "cross_task"),
        ("leaf_internal_test", "disease_validation", "cross_task"),
        ("leaf_train", "held_out", "vs_held_expected_beet_leaf_7_vs_sick_65"),
        ("leaf_validation", "held_out", "vs_held_expected_beet_leaf_7_vs_sick_65"),
        ("leaf_internal_test", "held_out", "vs_held_expected_beet_leaf_7_vs_sick_65"),
        ("disease_train", "held_out", "vs_held_expected_sick_39_vs_sick_65"),
        ("disease_validation", "held_out", "vs_held_expected_sick_39_vs_sick_65"),
        ("disease_internal_test", "held_out", "vs_held_expected_sick_39_vs_sick_65"),
    ]
    for a, b, scope in ps_pairs:
        ha = {r["image_md5"] for r in ps_named[a]}
        hb = {r["image_md5"] for r in ps_named[b]}
        ov = len(ha & hb)
        if scope in ("same_task", "cross_task"):
            status = "PASS" if ov == 0 else "FAIL"
        else:
            # Expected: sick_65 (held) shares MD5 with beet/leaves/7 and sick_39 (whichever single split holds that MD5)
            status = "INFO_EXPECTED_HELD_DUPLICATE" if ov <= 1 else "FAIL"
        hash_leak_rows.append({
            "dataset": "plant_seg",
            "scope": scope,
            "split_a": a,
            "split_b": b,
            "overlapping_md5": ov,
            "status": status,
        })

    # 4. PlantSeg image & mask readability + dim check (100% of 232 eligible)
    ps_missing = 0
    ps_corrupt = 0
    ps_dim_mismatch = 0
    ps_mask_sep_fail = 0
    for r in (
        leaf_splits["train"] + leaf_splits["validation"] + leaf_splits["internal_test"]
        + dis_splits["train"] + dis_splits["validation"] + dis_splits["internal_test"]
    ):
        ip = dc.PLANTSEG_DATASET_PATH / r["image_rel_path"]
        mp = dc.PLANTSEG_DATASET_PATH / r["original_mask_rel_path"]
        if not ip.exists() or not mp.exists():
            ps_missing += 1
            continue
        if r["mask_type"] != "original_grayscale":
            ps_mask_sep_fail += 1
        try:
            with Image.open(ip) as im, Image.open(mp) as mk:
                tr_sz = ImageOps.exif_transpose(im).size
                if tr_sz != mk.size or mk.mode != "L":
                    ps_dim_mismatch += 1
        except Exception:
            ps_corrupt += 1

    # 5. Agri canonical label consistency & sample PIL verify() across splits
    agri_corrupt = 0
    sample_check = []
    for sp in SPLITS:
        sample_check.extend(split_buckets[sp][:200])
    sample_check.extend(external_plantdoc[:100])
    def check_p(rec):
        fp = dc.AGRI_DATASET_PATH / rec["release_path"]
        try:
            with Image.open(fp) as im:
                im.verify()
            return True
        except Exception:
            return False
    with ThreadPoolExecutor(max_workers=8) as ex:
        for ok in ex.map(check_p, sample_check):
            if not ok:
                agri_corrupt += 1

    write_csv(OUT_DIR / "duplicate_group_leakage_report.csv", dup_leak_rows)
    write_csv(OUT_DIR / "image_hash_leakage_report.csv", hash_leak_rows)

    integrity = {
        "agri_missing_files": missing_agri_files,
        "agri_sample_pil_checked": len(sample_check),
        "agri_sample_pil_corrupt": agri_corrupt,
        "agri_cross_split_md5_candidates_hashed": len(cross_split_cand),
        "agri_cross_split_md5_leak_pairs": {f"{a}__{b}": c for (a, b), c in agri_md5_leaks_by_pair.items()},
        "agri_cross_split_md5_leak_samples": agri_md5_leak_samples,
        "plantseg_missing_files": ps_missing,
        "plantseg_corrupt_files": ps_corrupt,
        "plantseg_dim_mismatches": ps_dim_mismatch,
        "plantseg_orig_vs_exp_sep_failures": ps_mask_sep_fail,
        "all_group_leakage_pass": all(r["status"] == "PASS" for r in dup_leak_rows),
        "plantseg_hash_leakage_pass": all(
            r["status"] != "FAIL" for r in hash_leak_rows if r["dataset"] == "plant_seg"
        ),
    }
    print(f"  Integrity summary: {json.dumps({k: v for k, v in integrity.items() if k != 'agri_cross_split_md5_leak_samples'})}", flush=True)
    return dup_leak_rows, hash_leak_rows, integrity


def write_distributions_and_reports(
    split_buckets,
    external_plantdoc,
    held_or_excluded,
    class_split_notes,
    leaf_splits,
    dis_splits,
    ps_held,
    sev_candidates,
    ps_strata_summary,
    integrity,
    elapsed_s: float,
):
    print("[Stage 6] Writing distribution CSVs, JSON summary, config, and report...", flush=True)

    # split_class_distribution.csv
    cls_counts = defaultdict(Counter)
    cls_grps = defaultdict(lambda: defaultdict(set))
    for sp in SPLITS:
        for r in split_buckets[sp]:
            eff = r["effective_label"]
            cls_counts[eff][sp] += 1
            cls_grps[eff][sp].add(r["duplicate_group_id"])
    for r in external_plantdoc:
        cls_counts[r["effective_label"]]["external_eval_plantdoc"] += 1

    dist_cls_rows = []
    for eff in sorted(cls_counts.keys()):
        tr = cls_counts[eff]["train"]
        va = cls_counts[eff]["validation"]
        te = cls_counts[eff]["internal_test"]
        pd = cls_counts[eff]["external_eval_plantdoc"]
        int_tot = tr + va + te
        tr_pct = round(100.0 * tr / int_tot, 2) if int_tot else 0.0
        va_pct = round(100.0 * va / int_tot, 2) if int_tot else 0.0
        te_pct = round(100.0 * te / int_tot, 2) if int_tot else 0.0
        dist_cls_rows.append({
            "effective_label": eff,
            "internal_total": int_tot,
            "train_imgs": tr,
            "validation_imgs": va,
            "internal_test_imgs": te,
            "train_pct": tr_pct,
            "validation_pct": va_pct,
            "internal_test_pct": te_pct,
            "train_groups": len(cls_grps[eff]["train"]),
            "validation_groups": len(cls_grps[eff]["validation"]),
            "internal_test_groups": len(cls_grps[eff]["internal_test"]),
            "external_plantdoc_imgs": pd,
            "split_strategy_note": class_split_notes.get(eff, "external_plantdoc_only"),
        })
    write_csv(OUT_DIR / "split_class_distribution.csv", dist_cls_rows)

    # split_source_distribution.csv
    src_counts = defaultdict(Counter)
    for sp in SPLITS:
        for r in split_buckets[sp]:
            src_counts[r["source"]][sp] += 1
    for r in external_plantdoc:
        src_counts[r["source"]]["external_eval_plantdoc"] += 1
    for r in held_or_excluded:
        src_counts[r["source"]]["excluded_or_held"] += 1

    dist_src_rows = []
    for src in sorted(src_counts.keys()):
        c = src_counts[src]
        tot = sum(c.values())
        dist_src_rows.append({
            "source": src,
            "total_imgs": tot,
            "train_imgs": c["train"],
            "validation_imgs": c["validation"],
            "internal_test_imgs": c["internal_test"],
            "external_eval_plantdoc_imgs": c["external_eval_plantdoc"],
            "excluded_or_held_imgs": c["excluded_or_held"],
        })
    write_csv(OUT_DIR / "split_source_distribution.csv", dist_src_rows)

    # reproducibility_config.json
    repro_cfg = {
        "phase": "1.5",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "script": "backend/preprocessing/split_datasets_phase1_5.py",
        "random_seed": SEED,
        "target_ratios": TARGET_RATIOS,
        "agri_grouping_key": "duplicate_group_id (D4 PV+NPD; camera_stem TomatoLeaf; singleton auxiliary)",
        "plantseg_grouping_key": "image_md5",
        "plantseg_experimental_thresholds": list(EXPERIMENTAL_THRESHOLDS),
        "plantseg_threshold_finalized": False,
        "severity_formula": "(Disease-affected leaf pixels / Total leaf pixels) * 100",
        "severity_labels_generated": False,
        "dataset_config_module": "backend/config/dataset_config.py",
        "agri_dataset_path_ref": "AGRI_DATASET_PATH",
        "plantseg_dataset_path_ref": "PLANTSEG_DATASET_PATH",
        "output_dir": "backend/datasets/manifests/phase1_5",
    }
    (OUT_DIR / "reproducibility_config.json").write_text(json.dumps(repro_cfg, indent=2), encoding="utf-8")

    # phase1_5_split_summary.json
    int_total = sum(len(split_buckets[s]) for s in SPLITS)
    excl_reason_counts = Counter(r["exclusion_reason"] for r in held_or_excluded)
    summary = {
        "agri_foundation": {
            "total_metadata_rows": int_total + len(external_plantdoc) + len(held_or_excluded),
            "internal_eligible_total": int_total,
            "train": len(split_buckets["train"]),
            "validation": len(split_buckets["validation"]),
            "internal_test": len(split_buckets["internal_test"]),
            "train_pct": round(100.0 * len(split_buckets["train"]) / int_total, 2),
            "validation_pct": round(100.0 * len(split_buckets["validation"]) / int_total, 2),
            "internal_test_pct": round(100.0 * len(split_buckets["internal_test"]) / int_total, 2),
            "external_eval_plantdoc": len(external_plantdoc),
            "excluded_and_held_total": len(held_or_excluded),
            "excluded_by_reason": dict(excl_reason_counts),
            "unique_effective_labels_internal": len({r["effective_label"] for s in SPLITS for r in split_buckets[s]}),
            "split_strategy_counts": dict(Counter(class_split_notes.values())),
        },
        "plantseg": {
            "total_records": 234,
            "eligible_records": 232,
            "held_out_records": len(ps_held),
            "held_out_items": [f"{r['species']}/{r['image_stem']}" for r in ps_held],
            "leaf_segmentation": {s: len(leaf_splits[s]) for s in SPLITS},
            "disease_segmentation": {s: len(dis_splits[s]) for s in SPLITS},
            "strata_by_md5": ps_strata_summary,
            "severity_candidates_count": len(sev_candidates),
            "experimental_thresholds": list(EXPERIMENTAL_THRESHOLDS),
            "threshold_finalized": False,
        },
        "integrity_and_leakage": integrity,
        "elapsed_seconds": round(elapsed_s, 1),
    }
    (OUT_DIR / "phase1_5_split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # phase1_5_dataset_splitting_report.md
    a_sum = summary["agri_foundation"]
    p_sum = summary["plantseg"]
    md5_note = (
        "**`0` cross-split exact MD5 overlaps** across `train`, `validation`, `internal_test`, and `external_eval_plantdoc`!"
        if not integrity["agri_cross_split_md5_leak_pairs"]
        else f"**WARNING:** Exact MD5 overlaps detected outside PV+NPD grouping scope: `{integrity['agri_cross_split_md5_leak_pairs']}` (see `image_hash_leakage_report.csv` and Section 5)."
    )

    md_lines = [
        "# Phase 1.5 — Controlled, Group-Aware Dataset Splitting Report",
        "",
        "- **Status:** Candidate splits generated reproducibly (`SEED = 42`). **Do NOT start model training until approved.**",
        "- **Primary Datasets:**",
        "  1. **Agri-Foundation-145k** (`dataset_config.AGRI_DATASET_PATH` — classification)",
        "  2. **PlantSeg** (`dataset_config.PLANTSEG_DATASET_PATH` — leaf & disease-region segmentation, future severity estimation)",
        "- **Safety:** Original datasets and Phase 1.4 manifests untouched. Zero images deleted, copied, moved, renamed, or augmented.",
        "",
        "---",
        "",
        "## 1. Agri-Foundation-145k Classification Splits (`70% / 15% / 15%` Target)",
        "",
        f"Total `metadata.csv` records accounted for: **`{a_sum['total_metadata_rows']:,}`**",
        "",
        "| Bucket | Images | % of Internal Eligible | Notes |",
        "|---|---:|---:|---|",
        f"| `classification_train.csv` | **`{a_sum['train']:,}`** | `{a_sum['train_pct']}%` | Grouped by `duplicate_group_id` |",
        f"| `classification_validation.csv` | **`{a_sum['validation']:,}`** | `{a_sum['validation_pct']}%` | Grouped by `duplicate_group_id` |",
        f"| `classification_internal_test.csv` | **`{a_sum['internal_test']:,}`** | `{a_sum['internal_test_pct']}%` | Grouped by `duplicate_group_id` |",
        f"| **Internal Eligible Subtotal** | **`{a_sum['internal_eligible_total']:,}`** | `100.00%` | `{a_sum['unique_effective_labels_internal']}` unique `effective_label`s |",
        f"| `classification_external_eval_plantdoc.csv` | **`{a_sum['external_eval_plantdoc']:,}`** | — | Strictly isolated external domain-shift eval (`allow_in_train/val = no`) |",
        f"| `classification_excluded_and_held.csv` | **`{a_sum['excluded_and_held_total']:,}`** | — | `crop_only_no_disease`: `{excl_reason_counts.get('crop_only_no_disease', 0):,}` (`18` classes); `tomatoleaf_conflicting_camera_stem`: `{excl_reason_counts.get('tomatoleaf_conflicting_camera_stem', 0):,}` (`183` stems) |",
        "",
        f"- **Class split strategy counts:** `{a_sum['split_strategy_counts']}`",
        "- See [split_class_distribution.csv](split_class_distribution.csv) and [split_source_distribution.csv](split_source_distribution.csv) for exact per-class and per-source allocations.",
        "",
        "---",
        "",
        "## 2. PlantSeg Segmentation Candidate Splits (`image_md5`-Grouped)",
        "",
        f"Total validated PlantSeg records: **`234`** (`232` eligible across `192` unique `image_md5`s; **`2` held out**: `beet/sick_65`, `rye/sick_117`).",
        "",
        "| Task | `train` | `validation` | `internal_test` | Total Eligible |",
        "|---|---:|---:|---:|---:|",
        f"| **Leaf segmentation** (`plantseg_leaf_seg_*.csv`) | **`{p_sum['leaf_segmentation']['train']}`** | **`{p_sum['leaf_segmentation']['validation']}`** | **`{p_sum['leaf_segmentation']['internal_test']}`** | **`{sum(p_sum['leaf_segmentation'].values())}`** |",
        f"| **Disease segmentation** (`plantseg_disease_seg_*.csv`) | **`{p_sum['disease_segmentation']['train']}`** | **`{p_sum['disease_segmentation']['validation']}`** | **`{p_sum['disease_segmentation']['internal_test']}`** | **`{sum(p_sum['disease_segmentation'].values())}`** |",
        "",
        "- **Cross-task leakage prevention:** Shared `beet` images (`40` unique MD5s, including `beet/leaves/7` ↔ `beet/sick_39`) were assigned the **same split** across both task manifests.",
        "- **Original vs. experimental mask separation:** Original grayscale masks are kept exclusively in `plantseg_{leaf,disease}_seg_{split}.csv`; candidate binary mask manifests for thresholds **`64`**, **`128`**, and **`192`** are written separately as `plantseg_{leaf,disease}_seg_thr_{64,128,192}_{split}.csv` (`threshold_finalized = no`).",
        "- **Severity estimation readiness:** [plantseg_severity_candidates.csv](plantseg_severity_candidates.csv) tracks the **`12` candidate paired beet items** (`11` single-leaf pairs + `1` conditional `leaf_7` ↔ `sick_39` pair). Intended formula: `Disease severity (%) = (Disease-affected leaf pixels / Total leaf pixels) × 100`. **No severity percentages or grade labels were assigned.**",
        "- **Held out:** [plantseg_held_out.csv](plantseg_held_out.csv) (`beet/sick_65`, `rye/sick_117`).",
        "",
        "---",
        "",
        "## 3. Leakage & Integrity Verification",
        "",
        f"- **Agri `duplicate_group_id` & `release_path` leakage:** **`{'PASS (0 overlaps)' if integrity['all_group_leakage_pass'] else 'FAIL'}`** ([duplicate_group_leakage_report.csv](duplicate_group_leakage_report.csv)).",
        f"- **Agri cross-split exact MD5 check (`{integrity['agri_cross_split_md5_candidates_hashed']:,}` size-collision candidates hashed):** {md5_note}",
        f"- **PlantSeg `image_md5` leakage (same-task & cross-task):** **`{'PASS (0 leaks)' if integrity['plantseg_hash_leakage_pass'] else 'FAIL'}`** ([image_hash_leakage_report.csv](image_hash_leakage_report.csv)).",
        f"- **Missing Agri files:** `{integrity['agri_missing_files']}` | **Sampled Agri PIL `verify()` corrupt (`{integrity['agri_sample_pil_checked']}` checked):** `{integrity['agri_sample_pil_corrupt']}`.",
        f"- **Missing PlantSeg files:** `{integrity['plantseg_missing_files']}` | **Corrupt PlantSeg files:** `{integrity['plantseg_corrupt_files']}` | **EXIF/mask dimension mismatches:** `{integrity['plantseg_dim_mismatches']}` | **Original/experimental separation failures:** `{integrity['plantseg_orig_vs_exp_sep_failures']}`.",
        "",
        "---",
        "",
        "## 4. Pending Manual Decisions (NOT Automatically Resolved)",
        "",
        "1. **`23` `keep_separate_pending_review` classes** remain separate pending taxonomy review.",
        "2. **Auxiliary source roles** (`cassava`, `plantwild`, `plantseg_agri_subset`, `wheat`) — currently included as singletons inside the Agri-Foundation candidate split per Phase 1.5 scope, pending confirmation of whether any should be isolated or D4-deduplicated further.",
        "3. **Final PlantSeg mask threshold** (`64` vs `128` vs `192`).",
        "4. **Visual verification of the `11` single-leaf beet severity candidate pairs** and **conditional `beet/leaves/7` ↔ `beet/sick_39` pair**.",
        "5. **`183` conflicting `tomatoleaf` camera stems (`765` rows)** and **`18` crop-only classes (`4,838` rows)** remain excluded/held.",
        "",
        "---",
        "",
        "## 5. Reproducibility & Deliverables Checklist",
        "",
        "- Reproducible script: [split_datasets_phase1_5.py](../../../preprocessing/split_datasets_phase1_5.py)",
        "- Config: [reproducibility_config.json](reproducibility_config.json)",
        "- Summary JSON: [phase1_5_split_summary.json](phase1_5_split_summary.json)",
        f"- Total runtime: `{elapsed_s:.1f}s`",
        "",
        "### Note on Unscanned Auxiliary Source MD5 Collisions",
    ]
    if integrity["agri_cross_split_md5_leak_samples"]:
        md_lines.append("Sample exact MD5 matches discovered across splits (from auxiliary sources outside PV+NPD D4 scope):")
        for s in integrity["agri_cross_split_md5_leak_samples"][:10]:
            md_lines.append(f"- `{s['md5'][:12]}...` in `{s['splits']}`: `{s['paths']}`")
    else:
        md_lines.append("None detected (`0` cross-split exact MD5 collisions across all `139,148` indexed Agri-Foundation files).")

    (OUT_DIR / "phase1_5_dataset_splitting_report.md").write_text("\n".join(md_lines), encoding="utf-8")


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)

    split_buckets, external_plantdoc, held_or_excluded, class_split_notes = run_agri_splitting(rng)
    leaf_splits, dis_splits, ps_held, sev_candidates, ps_strata_summary = run_plantseg_splitting(rng)
    _, _, integrity = run_leakage_and_integrity_checks(
        split_buckets, external_plantdoc, held_or_excluded, leaf_splits, dis_splits, ps_held
    )
    elapsed = time.time() - t0
    write_distributions_and_reports(
        split_buckets, external_plantdoc, held_or_excluded, class_split_notes,
        leaf_splits, dis_splits, ps_held, sev_candidates, ps_strata_summary,
        integrity, elapsed,
    )
    print(f"\nPhase 1.5 completed in {elapsed:.1f}s. Outputs written to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
