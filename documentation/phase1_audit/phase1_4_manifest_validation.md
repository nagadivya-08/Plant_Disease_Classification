# Phase 1.4 — Manifest & Duplicate-Group Validation Report

- **Mode:** Strictly read-only validation of all Phase 1.3 manifests under `backend/datasets/manifests/` and experimental binary masks under `backend/datasets/{leaf,disease}_segmentation/experimental_masks/`.
- **Original Datasets:** Untouched (`E:\Datasets\agri_foundation_v1`, `E:\Datasets\plant_seg`). No images deleted, renamed, moved, split, or modified; no models trained.
- **Visual Contact Sheets Generated:**
  - [largest_dup_groups_sheet_1.png](file:///c:/Users/nagad/OneDrive/Desktop/Major_Project/documentation/phase1_audit/phase1_4/largest_dup_groups_sheet_1.png) *(Ranks 1–10)*
  - [largest_dup_groups_sheet_2.png](file:///c:/Users/nagad/OneDrive/Desktop/Major_Project/documentation/phase1_audit/phase1_4/largest_dup_groups_sheet_2.png) *(Ranks 11–20)*

---

## Executive Verdict: **READY FOR CONTROLLED DATASET SPLITTING** *(with documented guardrails)*

All `6` manifests and all `696` experimental binary masks passed integrity validation with **`0` missing files**, **`0` unreadable images** (`8,219` PIL-verified), **`0` invalid labels**, **`0` inconsistent group metadata rows**, **`0` cross-label true duplicates** (verified visually), and **`0` PlantSeg mask or task-separation defects**. Splitting may proceed **provided** the guardrails listed in Section 5 are strictly enforced.

---

## 1. Summary of Records Checked

| Check Scope | Checked | Issues / Failures |
|---|---:|---:|
| `metadata.csv` file existence (Agri-Foundation-145k) | **`144,751`** | **`0` missing** |
| PIL `verify()` image readability (all `tomatoleaf`, all `plantdoc`, all `4` PNGs, + 25/class across all 215 classes) | **`8,219`** | **`0` unreadable** |
| `canonical_label_map_proposed.csv` rows & metadata sync | **`215`** | **`0` mismatches** |
| `class_support_summary.csv` rows & metadata sync | **`215`** | **`0` mismatches** |
| `tomatoleaf_conflicts.csv` rows, paths, labels, hold status | **`984`** | **`0` missing / invalid / bad status** |
| `dataset_source_roles.csv` rows & `plantdoc` block check | **`9`** | **`0` issues** (`plantdoc` blocked from train/val) |
| `duplicate_groups.csv` rows / unique paths / metadata consistency | **`90,577`** (`56,540` groups) | **`0` duplicates / `0` inconsistent / `0` invalid** |
| `plantseg_eligibility.csv` rows (vs `234` JPG + `234` PNG on disk) | **`234`** | **`0` missing / EXIF / format / leak issues** |
| PlantSeg experimental binary masks (`64`, `128`, `192`) | **`696`** | **`0` missing / corrupt / non-binary / area mismatch** |

---

## 2. Duplicate Group Validation (`duplicate_groups.csv`)

### Group-Size Distribution (`56,540` Total Groups, `90,577` Images)

| `group_size` | Number of Groups | Total Images | % of All PV+NPD Images |
|---:|---:|---:|---:|
| `1` *(singleton)* | `36,152` | `36,152` | `39.91%` |
| `2` | `9,956` | `19,912` | `21.98%` |
| `3` | `8,015` | `24,045` | `26.55%` |
| `4` | `2,222` | `8,888` | `9.81%` |
| `5` | `40` | `200` | `0.22%` |
| `6` | `3` | `18` | `0.02%` |
| `8` | `6` | `48` | `0.05%` |
| `9` *(max)* | `146` | `1,314` | `1.45%` |
| **Total** | **`56,540`** | **`90,577`** | **`100.00%`** |

### Structural & Label Consistency
- **Unique `release_path` entries:** `90,577 / 90,577` (`0` duplicated rows).
- **Inconsistent group metadata (`group_size`, `is_grouped_duplicate`, `group_sources`, `cross_source_group`, `has_conflicting_disease_label`):** **`0`**.
- **Invalid or mismatched `effective_label` rows:** **`0`**.
- **Conflicting `effective_label` groups:** **`0`**.
- **Cross-`original_class` groups mapped to the same accepted `effective_label`:** **`1,199`** *(all expected equivalent merges, e.g., `pepper_,_bell_bacterial_spot` ↔ `pepper_bell_bacterial_spot`)*.

### Top 20 Largest Duplicate Groups Verification (`all-pairs`, `36` pairs each = `720` pairs)

All `20` largest groups have **`size = 9`** inside **`potato_healthy`** (`1` `plantvillage` original + `7` D4 rotated/flipped `new_plant_diseases` copies + `1` cool/blue color-temperature-shifted `new_plant_diseases` copy).

| Rank | Group ID | Size | Class | `min_pair_r` | `max_pair_MAD` | Threshold Flags (`r<0.96` or `MAD>12`) | Visual Result |
|---:|---|---:|---|---:|---:|---:|---|
| 1 | `DG_027714` | 9 | `potato_healthy` | 0.9791 | 11.17 | 0 | **Genuine same leaf** |
| 2 | `DG_027715` | 9 | `potato_healthy` | 0.9819 | 10.14 | 0 | **Genuine same leaf** |
| 3 | `DG_027716` | 9 | `potato_healthy` | 0.9701 | 9.48 | 0 | **Genuine same leaf** |
| 4 | `DG_027717` | 9 | `potato_healthy` | 0.9639 | 11.81 | 0 | **Genuine same leaf** |
| 5 | `DG_027718` | 9 | `potato_healthy` | 0.9841 | 7.37 | 0 | **Genuine same leaf** |
| 6 | `DG_027719` | 9 | `potato_healthy` | 0.9814 | 11.38 | 0 | **Genuine same leaf** |
| 7 | `DG_027720` | 9 | `potato_healthy` | 0.9775 | 12.39 | 3 *(color-tint drift)* | **Genuine same leaf** |
| 8 | `DG_027721` | 9 | `potato_healthy` | 0.9779 | 12.09 | 3 *(color-tint drift)* | **Genuine same leaf** |
| 9 | `DG_027722` | 9 | `potato_healthy` | 0.9543 | 10.52 | 4 *(color-tint drift)* | **Genuine same leaf** |
| 10 | `DG_027723` | 9 | `potato_healthy` | 0.9771 | 9.45 | 0 | **Genuine same leaf** |
| 11 | `DG_027724` | 9 | `potato_healthy` | 0.9820 | 8.17 | 0 | **Genuine same leaf** |
| 12 | `DG_027725` | 9 | `potato_healthy` | 0.9831 | 8.05 | 0 | **Genuine same leaf** |
| 13 | `DG_027726` | 9 | `potato_healthy` | 0.9844 | 8.01 | 0 | **Genuine same leaf** |
| 14 | `DG_027727` | 9 | `potato_healthy` | 0.9819 | 10.12 | 0 | **Genuine same leaf** |
| 15 | `DG_027728` | 9 | `potato_healthy` | 0.9741 | 10.23 | 0 | **Genuine same leaf** |
| 16 | `DG_027729` | 9 | `potato_healthy` | 0.9799 | 12.26 | 4 *(color-tint drift)* | **Genuine same leaf** |
| 17 | `DG_027730` | 9 | `potato_healthy` | 0.9653 | 12.78 | 4 *(color-tint drift)* | **Genuine same leaf** |
| 18 | `DG_027731` | 9 | `potato_healthy` | 0.9836 | 8.78 | 0 | **Genuine same leaf** |
| 19 | `DG_027732` | 9 | `potato_healthy` | 0.9793 | 10.61 | 0 | **Genuine same leaf** |
| 20 | `DG_027733` | 9 | `potato_healthy` | 0.9815 | 11.37 | 0 | **Genuine same leaf** |

- **Visual inspection verdict on contact sheets:** **20 / 20 (`100%`)** groups are unmistakably the same underlying leaf. The `18` minor threshold flags across `#7, #8, #9, #16, #17` are caused solely by slight cool-tint color augmentation on member #9 (notice `min_pair_r >= 0.9543`, `max_pair_MAD <= 12.78`) — **zero false-positive chaining.**

### Broader Transitive Chaining Check (`355` Groups, `1,669` Anchor Pairs)
- Checked all `155` groups with `size >= 6` + `200` deterministically sampled groups with `size 3–5`.
- **`1` group flagged:** `DG_003981` (`apple_scab`, `size=6`, `bad_vs_member0=2`, **`worst_r = 0.9519`**, **`worst_mad = 6.66`**) — borderline `0.008` below `r=0.96` with very low `MAD=6.66`, consistent with slight augmentation/resampling drift rather than distinct leaves.

### Cross-Effective-Label & Out-of-Scope Duplicate Findings
- Checked **all `9` multi-class crops inside `plantvillage` + `new_plant_diseases`** (`46,671` unique group representatives) for exact canonical-D4 `dHash` collisions across different `effective_label`s:
  - `apple` (5,200 reps), `cherry` (1,904), `corn` (4,371), `grape` (4,485), `pepper_bell` (2,978), `potato` (2,766), `strawberry` (2,020): **`0` candidates**.
  - `peach` (3,377 reps): `1` hash collision → **`0`** passed `r>=0.90, MAD<=20`.
  - `tomato` (19,570 reps): `45` hash collisions → **`1`** passed `r>=0.90, MAD<=20`:
    - `tomato_bacterial_spot/plantvillage_image-02175.jpg` vs `tomato_yellow_curl_virus/plantvillage_image-00183.jpg` (`r=0.9007`, `MAD=15.33`).
    - **Visually inspected both images directly:** **Two completely different tomato leaves** sharing a centered vertical silhouette on PlantVillage's uniform gray background. **Not a duplicate.**
- **Result:** **`0` verified cross-effective-label duplicates** found within PV+NPD exact canonical-D4 hash buckets. *(Note: external auxiliary sources `plantwild`, `plantseg_agri_subset`, `cassava`, and `wheat` were outside this PV+NPD grouping pass; check them if later combined into the same train/val/test split.)*

---

## 3. Classification Manifests Validation

- **Path existence:** `144,751 / 144,751` rows in `metadata.csv` exist on disk (`0` missing).
- **Readability (`PIL verify`):** `8,219 / 8,219` checked images readable (`0` corrupt), covering all `984` `tomatoleaf`, all `2,560` `plantdoc`, all `4` `.png` files, and up to `25` images per class across all `215` classes.
- **Label integrity:** `canonical_label_map_proposed.csv` (`215`) and `class_support_summary.csv` (`215`) match `metadata.csv` exact class sets and image counts with **`0` mismatches**.
- **Crop-only exclusion:** All `18` crop-only classes (`4,838` images) have `included_in_disease_classification = no`.
- **TomatoLeaf hold status:** All `984` records validated (`0` missing, `0` invalid labels, `0` status mismatches). All `183` conflicting `IMG_xxxx` stems (`765` rows) remain `hold_conflicting_labels`; all `125` non-conflicting stems (`219` rows) remain `preserve_non_conflicting`.
- **Domain source roles:** `dataset_source_roles.csv` (`9` rows) preserves all source metadata and strictly blocks `plantdoc` from train and validation (`allow_in_train = no`, `allow_in_val = no`).

---

## 4. PlantSeg Manifest & Experimental Masks Validation

- **Record completeness:** `234 / 234` disk `.jpg` images and `234 / 234` disk original grayscale `.png` masks are represented (`0` missing).
- **EXIF alignment:** `0` mismatches between recorded `exif_transpose_required` flags and actual EXIF tags; `0` dimension mismatches after EXIF transpose.
- **Original grayscale masks unchanged:** Verified mode `L`, dimensions matched to EXIF-transposed images, and representative masks still retain full anti-aliased grayscale values (`>2` unique values).
- **Held annotations isolated:** `beet/sick_65` (`hold_duplicate_inconsistent_mask`) and `rye/sick_117` (`hold_empty_mask_unresolved`) have **`0`** experimental masks generated (`held_records_with_exp_masks = 0`).
- **Experimental binary masks (`64`, `128`, `192`):** **`696 / 696`** exist, are readable mode `L`, match original mask dimensions, contain strictly `{0, 255}` pixel values, and match recorded `fg_pct_thr_*` within `0.001%` (`0` bad, `0` missing, `0` area mismatches).
- **Task separation:** `0` cross-task eligibility leaks (`leaves_segmentation` and `disease_segmentation` remain strictly separate).
- **Paired severity evaluation counts:**
  - `candidate_single_leaf_verify_visual`: `22` rows (`11` beet pairs)
  - `conditional_after_visual_review_sick_39_only`: `2` rows (`beet/leaves/7` ↔ `beet/sick_39`)
  - `no_multi_leaf_scope_mismatch`: `56` rows (`28` beet pairs)
  - `no_unpaired`: `152` rows | `no_held_duplicate`: `1` | `no_held_empty_mask`: `1`

---

## 5. Issues & Open Decisions Requiring Manual Confirmation

1. **Before finalizing classification taxonomy:** Resolve (or keep separate) the **`23` `keep_separate_pending_review` classes** and confirm exclusion of the **`18` crop-only classes (`4,838` imgs)**.
2. **Before using `tomatoleaf`:** Decide whether to visually inspect/resolve the **`183` held conflicting stems (`765` imgs)** or exclude them from supervised training/evaluation.
3. **Before mixing auxiliary sources (`plantwild`, `plantseg_agri_subset`, `cassava`, `wheat`):** Confirm their exact train/val/eval roles and run a D4 duplicate check if mixed with PV+NPD or each other.
4. **Before finalizing PlantSeg preprocessing:**
   - Visually sign off on the `11` candidate single-leaf beet pairs (+ conditional `leaf_7` ↔ `sick_39`) for paired severity-area evaluation.
   - Select the **final mask binarization threshold** (`64` vs `128` vs `192`).
   - Remember to group PlantSeg splits by **`image_md5`** so `beet/leaves/7` and `beet/sick_39` stay in the same split.
5. **Minor informational note:** Slight color-augmented copies of the same leaf can sit near `r = 0.95` / `MAD = 12.5` (seen in 5 of top-20 `potato_healthy` groups and `DG_003981`), meaning **even if** splitting strictly by `duplicate_group_id` blocks all `20,388` detected groups, consider running a quick **same-class color-insensitive check** (e.g., grayscale normalized correlation or CNN embedding similarity) inside `new_plant_diseases` later if ultra-strict zero-leakage guarantees are required (especially for `tomato_yellow_curl_virus`).

---

## Recommendation: Ready for Dataset Splitting?

**Yes — ready for controlled, group-aware dataset splitting (`Phase 1.5`)** under the following mandatory rules:
1. Split PV+NPD strictly using **`GroupStratified` / `GroupShuffleSplit` on `duplicate_group_id`** (never random image-level splitting).
2. Keep **`plantdoc`** strictly isolated as the **external domain-shift evaluation set** (never in train/val).
3. Exclude the **`18` crop-only classes** and **`183` held `tomatoleaf` stems** from disease-classification splits.
4. Keep **`beet/sick_65`** and **`rye/sick_117`** excluded from PlantSeg splits, group PlantSeg by **`image_md5`**, keep leaf and disease segmentation splits separate, and apply `ImageOps.exif_transpose()` to RGB photos only.
