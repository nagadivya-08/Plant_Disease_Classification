# Phase 1.6 — Final Dataset Audit Report (Read-Only)

- **Mode:** Strictly read-only audit of all Phase 1.5 deliverables under `backend/datasets/manifests/phase1_5/`.
- **Modifications Made:** **None** to original datasets, Phase 1.4 manifests, Phase 1.5 splits, labels, or thresholds. No models trained; no severity grades assigned.
- **Companion Deliverables:**
  - [phase1_6_class_support_review.csv](phase1_6_class_support_review.csv) — Support, split ratios, deviation, sources, and unresolved flags for all `155` internal + `2` PlantDoc-only `effective_label`s (`157` total).
  - [phase1_6_final_approval_checklist.md](phase1_6_final_approval_checklist.md) — Sign-off checklist for decisions requiring human approval before Phase 2.
  - Visual review sheets:
    - [plantseg_splits_samples_review.png](phase1_6_plantseg_visual_review/plantseg_splits_samples_review.png)
    - [severity_candidates_review.png](phase1_6_plantseg_visual_review/severity_candidates_review.png)

---

## 1. Phase 1.5 File Verification (`38 / 38` Valid)

All **`38`** files in `backend/datasets/manifests/phase1_5/` exist, are non-empty, parse cleanly (CSV/JSON/MD), and pass integrity checks (**`0` invalid/corrupt files**).

Key checksums (`SHA-256` prefix, 16 hex chars) and row counts:

| File | Rows | Bytes | `SHA-256[:16]` | Status |
|---|---:|---:|---|---|
| `classification_train.csv` | `95,560` | `28,179,515` | `2b009810a4c30104` | PASS |
| `classification_validation.csv` | `20,559` | `6,166,724` | `bf07c4e6a787f323` | PASS |
| `classification_internal_test.csv` | `20,530` | `6,219,261` | `990487eada203390` | PASS |
| `classification_external_eval_plantdoc.csv` | `2,499` | `704,477` | `9e5df50bfe5d6c54` | PASS |
| `classification_excluded_and_held.csv` | `5,603` | `1,033,525` | `a5d523b1b957133e` | PASS |
| `plantseg_leaf_seg_{train,validation,internal_test}.csv` | `57 / 13 / 13` | — | `d81ab53c` / `95a23656` / `5858bb7a` | PASS |
| `plantseg_disease_seg_{train,validation,internal_test}.csv` | `104 / 23 / 22` | — | `40a69088` / `5e655f9c` / `c5c35f2d` | PASS |
| `plantseg_{leaf,disease}_seg_thr_{64,128,192}_*.csv` (`18` files) | `83×3` + `149×3` | — | verified | PASS |
| `plantseg_held_out.csv` | `2` | `1,306` | `20058aa29f7909d5` | PASS |
| `plantseg_severity_candidates.csv` | `12` | `4,641` | `30f426b7d3f26b78` | PASS |
| `duplicate_group_leakage_report.csv` | `10` | `784` | `e5743fb900648971` | PASS |
| `image_hash_leakage_report.csv` | `24` | `2,005` | `f52df9c069bc800a` | PASS |
| `split_class_distribution.csv` | `157` | `14,650` | `067b982669cec0dc` | PASS |
| `split_source_distribution.csv` | `8` | `402` | `111acb56f3e4a0b2` | PASS |
| `phase1_5_split_summary.json` | — | `2,879` | `5888ff2878e9e9d7` | PASS |
| `reproducibility_config.json` | — | `873` | `4612e8dd2e093b74` | PASS |
| `phase1_5_dataset_splitting_report.md` | — | `5,374` | `a9aa0c87431d5723` | PASS |

---

## 2. Classification Distribution & `155` Effective Labels Review

- **Internal split totals:** `train = 95,560 (69.93%)` | `validation = 20,559 (15.05%)` | `internal_test = 20,530 (15.02%)` | **Total = `136,649`**.
- **Classes missing from any split:** **`0`** (`155 / 155` internal `effective_label`s appear in `train`, `validation`, **and** `internal_test`!).
- **Classes with ratio deviation `> 10%` from `70/15/15`:** **`1`** (`tomato_black_spot`: `n=3`, split `1 / 1 / 1` = `33.3% / 33.3% / 33.3%`, max dev `36.67%` — unavoidable mathematically for `n=3`!).
- **Support tiers across `155` internal `effective_label`s** (see [phase1_6_class_support_review.csv](phase1_6_class_support_review.csv)):
  - `sufficient` (`>= 100`): **`97`**
  - `limited` (`50–99`): **`31`**
  - `low` (`10–49`): **`24`**
  - `extremely_low` (`< 10`): **`3`** *(e.g. `tomato_black_spot` `n=3`, plus other low-support effective labels — inspect full CSV before setting loss weights / evaluation metrics)*
- **Unresolved manual-review `effective_label`s inside internal splits:** **`21`** (`apple_cedar_rust`, `apple_rust`, `banana_banana_black_streak`, `banana_banana_black_streak_banana_black_sigatoka_()`, `cherry_(including_sour)_healthy`, `cherry_(including_sour)_powdery_mildew`, `cherry_healthy`, `cherry_powdery_mildew`, `citrus_citrus_greening_disease`, `citrus_greening_disease`, `corn_(maize)_cercospora_spot_gray_spot`, `corn_(maize)_common_rust`, `corn_gray_spot`, `corn_rust`, `orange_haunglongbing_(citrus_greening)`, `pepper_bell_spot`, `tomato_black_spot`, `tomato_yellow_curl_virus`, `wheat_leafblight`, `wheat_wheat_bacterial_streak_(black_chaff)`, `wheat_wheat_rust`). The remaining `2` of the `23` `keep_separate_pending_review` classes are PlantDoc-only (see Section 3).

---

## 3. PlantDoc External Evaluation Isolation (`PASS`)

- `plantdoc` in `classification_train.csv`: **`0`**
- `plantdoc` in `classification_validation.csv`: **`0`**
- `plantdoc` in `classification_internal_test.csv`: **`0`**
- `plantdoc` in `classification_external_eval_plantdoc.csv`: **`2,499`**
- `plantdoc` in `classification_excluded_and_held.csv` (crop-only `pepper_bell`): **`61`**
- Total `2,499 + 61 = 2,560` — **exact match** with `metadata.csv`!
- **Important finding for Phase 2 evaluation:** Two `plantdoc` labels have **zero internal training examples**: **`corn_blight`** and **`tomato_yellow_virus`** (both kept separate under `keep_separate_pending_review`). When evaluating a `155`-class internal classifier on `classification_external_eval_plantdoc.csv`, these 2 classes cannot be scored as standard closed-set domain-shift classes unless mapped after human taxonomy approval or explicitly filtered out.

---

## 4. PlantSeg Visual Review & Threshold Comparison (`64`, `128`, `192`)

### Sample Inspection Across Splits
Visual inspection of [plantseg_splits_samples_review.png](phase1_6_plantseg_visual_review/plantseg_splits_samples_review.png) confirms clean RGB/mask/contour alignment across `train`, `validation`, and `internal_test` for both `beet` and `rye` and both `leaf` and `disease` tasks, including EXIF-transposed photos (`rye/IMG_0809` EXIF=6, `rye/sick_102` EXIF=8).

### Quantitative Threshold Delta Across All `232` Eligible Masks *(Relative to `128`; NOT finalized)*

| Subset | Masks | Median `64 vs 128` | Max `64 vs 128` | Median `192 vs 128` | Min `192 vs 128` | Most Sensitive Mask (`fg@128`) |
|---|---:|---:|---:|---:|---:|---|
| `beet__leaf_seg` | `45` | `+0.08%` | `+0.52%` | `-0.09%` | `-0.54%` | `13` (`2.87%`) |
| `rye__leaf_seg` | `38` | `+0.25%` | `+0.69%` | `-0.25%` | `-0.81%` | `P1010164` (`0.87%`) |
| `beet__disease_seg` | `55` | `+0.76%` | `+1.47%` | `-0.74%` | `-1.47%` | `sick_60` (`0.08%`) |
| `rye__disease_seg` | `94` | **`+2.77%`** | **`+6.81%`** | **`-2.82%`** | **`-6.30%`** | `sick_177` (`0.66%`) |

*(Note: threshold `64`, `128`, or `192` remains **unfinalized** pending human approval.)*

---

## 5. Review of All `12` PlantSeg Severity Candidates *(NO Grades Assigned)*

Visual inspection of [severity_candidates_review.png](phase1_6_plantseg_visual_review/severity_candidates_review.png) confirms:
- All **`12`** pairs (`11` `candidate_single_leaf_verify_visual` + `1` conditional `leaf_7 ↔ sick_39`) have **`100.0%` of disease pixels inside the leaf mask** across all three thresholds (`64`, `128`, `192`).
- Split assignment: **`8`** in `train`, **`2`** in `validation` (`leaf_19/sick_7`, `leaf_27/sick_33`), **`2`** in `internal_test` (`leaf_20/sick_17`, `leaf_44/sick_25`).
- Diagnostic `disease / leaf %` (for audit only — **no severity grades assigned**): ranges from **`0.23%`** (`leaf_20/sick_17`, `leaf_44/sick_25`) to **`11.79%`** (`leaf_29/sick_67`), shifting by `<= 0.11` percentage points between thresholds `64` and `192`.
- **Methodological note:** These `12` pairs are suitable for **sanity-checking pixel-based area computation**, not for training a standalone 4-grade (`0,1,2,3`) severity model (sample size is `12` single-crop `beet` images, all `< 12%` diagnostic ratio, with no `0%` healthy or heavily infected ground-truth pairs).

---

## 6. Independent Leakage Recheck (`PASS`)

Rechecked directly from Phase 1.5 CSVs (without relying on prior report flags):
- **Agri `duplicate_group_id` overlaps (all split pairs incl. `external_eval_plantdoc` & `excluded_and_held`):** **`0`**.
- **Agri `release_path` overlaps:** **`0`**.
- **PlantSeg `image_md5` overlaps (same-task & cross-task):** **`0`**.
- **PlantSeg held-out MD5 check:** `be04559fb7b8416734e5bf558c3bd08c` (`beet/sick_65`, held) shares MD5 solely with `beet/leaves/7` and `beet/sick_39`, **both** assigned to `train` (zero cross-split leakage).

---

## 7. Reproducibility Verification (`SEED = 42` — `PASS`)

Re-ran the exact `assign_groups_to_splits(..., random.Random(42))` logic **in memory only** (no files overwritten):
- **Agri-Foundation checked:** `136,649` rows → **`0` mismatches (`100.00%` exact match)**.
- **PlantSeg checked:** `232` rows → **`0` mismatches (`100.00%` exact match)**.
- **Overall:** **`exact_reproducible = True`**.
