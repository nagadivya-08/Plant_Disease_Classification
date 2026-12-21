# Phase 1.3 — Applied Dataset Preparation Policies & Decision Summary

All decisions below were applied strictly at the **manifest and derived-artifact level** under `backend/datasets/`. No original datasets under `E:\Datasets\agri_foundation_v1` or `E:\Datasets\plant_seg` were modified, renamed, moved, deleted, or merged. No final train/validation/test splits were created, and no models were trained.

---

## Output Files Generated

### Manifests (`backend/datasets/manifests/`)
1. [canonical_label_map_proposed.csv](file:///c:/Users/nagad/OneDrive/Desktop/Major_Project/backend/datasets/manifests/canonical_label_map_proposed.csv) — `215` rows (all original classes preserved with exact decisions & evidence).
2. [duplicate_groups.csv](file:///c:/Users/nagad/OneDrive/Desktop/Major_Project/backend/datasets/manifests/duplicate_groups.csv) — `90,577` rows (ALL `plantvillage` + `new_plant_diseases` images assigned a `duplicate_group_id`).
3. [tomatoleaf_conflicts.csv](file:///c:/Users/nagad/OneDrive/Desktop/Major_Project/backend/datasets/manifests/tomatoleaf_conflicts.csv) — `984` rows (`308` unique `IMG_xxxx` camera stems).
4. [plantseg_eligibility.csv](file:///c:/Users/nagad/OneDrive/Desktop/Major_Project/backend/datasets/manifests/plantseg_eligibility.csv) — `234` rows (per-task eligibility, EXIF flags, duplicate/empty holds, severity suitability, and experimental mask paths).
5. [class_support_summary.csv](file:///c:/Users/nagad/OneDrive/Desktop/Major_Project/backend/datasets/manifests/class_support_summary.csv) — `215` rows (support tiers; zero classes deleted).
6. [dataset_source_roles.csv](file:///c:/Users/nagad/OneDrive/Desktop/Major_Project/backend/datasets/manifests/dataset_source_roles.csv) — `9` rows (`8` Agri-Foundation sources + external `E:\Datasets\plant_seg`).

### Experimental Derived Masks (`backend/datasets/`)
- `backend/datasets/leaf_segmentation/experimental_masks/thr_{64,128,192}/{beet,rye}/` (`83 × 3 = 249` PNGs)
- `backend/datasets/disease_segmentation/experimental_masks/thr_{64,128,192}/{beet,rye}/` (`149 × 3 = 447` PNGs; `sick_65` and `rye/sick_117` held and excluded)
- **Total experimental binary masks:** `696` PNGs (`threshold_finalized = no`; original grayscale masks untouched on `E:\Datasets\plant_seg`).

---

## Summary Counts: Retained, Held, Excluded, and Grouped

### A. Canonical Label Mapping (`215` Original Classes, `144,751` Agri-Foundation Images)

| Decision | Original Classes | Images | Notes |
|---|---:|---:|---|
| `accepted_confirmed_equivalent` | **`79`** *(→ `39` canonical groups)* | *(within included)* | Verified identical crop & disease meanings (`pepper_,_bell_*`, `tomato_spider_mites_*`, repeated crop prefixes, `*_bing`/`*_copy`, malformed `()` wheat variants). |
| `keep_separate_distinct` | **`95`** | *(within included)* | Distinct biological classes preserved separate; crop recovered cleanly from `label` for `crop='unknown'` rows. |
| `keep_separate_pending_review` | **`23`** | *(within included)* | Kept **separate** (unresolved; no silent merging), including `cherry_(including_sour)_*`, `apple_rust`/`apple_cedar_rust`, `corn_blight`/`corn_rust`/`corn_gray_spot`, `pepper_bell_spot`, `tomato_black_spot`, `tomato_yellow_virus`, `wheat_wheat_rust`, `orange_haunglongbing`/`citrus_greening_disease`, and `wheat_wheat_bacterial_streak_(black_chaff)` (base name of accepted `black_chaff_()` variants). |
| **Subtotal Retained in Disease Classification** | **`197` original (`157` unique `effective_label`s)** | **`139,913`** | Includes `tomatoleaf` held stems noted separately below; no images deleted. |
| `exclude_from_disease_classification` | **`18`** *(crop-only)* | **`4,838`** | Kept outside the disease-classification label set (healthy/diseased status unrecoverable from metadata). |

### B. D4-Invariant Duplicate Grouping (`plantvillage` + `new_plant_diseases` — `90,577` Images)

Detection rule: 64-bit D4-invariant `dHash` (`id`, `rot90`, `rot180`, `rot270`, `flip_lr`, `flip_ud`, `transpose`, `transverse`) with `Hamming <= 4`, verified by aligned `64×64` **Pearson `r >= 0.96`** AND **RGB `MAD <= 12.0`**, grouped via Union-Find.

| Metric | Count |
|---|---:|
| Total PV + NPD images indexed | **`90,577`** |
| Total unique `duplicate_group_id`s | **`56,540`** *(implies **`34,037`** redundant transformed copies — **37.6%**!)* |
| Duplicate groups (`group_size > 1`) | **`20,388`** |
| Images inside duplicate groups (`is_grouped_duplicate = yes`) | **`54,425`** *(60.1% of PV+NPD; all retained, none deleted)* |
| Singleton images (`group_size = 1`) | **`36,152`** |
| Cross-source (`plantvillage` ↔ `new_plant_diseases`) duplicate groups | **`5,581`** |
| Internal `new_plant_diseases`-only duplicate groups | **`14,807`** |
| Internal `plantvillage`-only duplicate groups | **`0`** |
| Conflicting disease-label groups (within scanned `effective_label` scope) | **`0`** |
| Total verified transformed edges | **`52,930`** (`flip_lr: 15,539`, `rot180: 13,829`, `flip_ud: 7,874`, `rot270: 7,031`, `rot90: 7,023`, `transpose: 718`, `transverse: 716`, `id: 200`) |

> **Key insight:** Only **`200` of `52,930` (`0.38%`)** verified edges are unrotated identity matches. All members of every `duplicate_group_id` **must** remain inside the same split during future dataset splitting. Note: `tomato_yellow_curl_virus` (`5,185` imgs) produced `0` verified exact D4 matches at `r >= 0.96, MAD <= 12.0`; cross-disease (different `effective_label`) duplicate checks and non-D4 augmentations (e.g. color jitter/crops) were not scanned in this pass.

### C. `tomatoleaf` Conflicts (`984` Images, `308` Unique `IMG_xxxx` Stems)

| Status | Camera Stems | Images | Policy Applied |
|---|---:|---:|---|
| `hold_conflicting_labels` | **`183`** | **`765`** | Placed on **hold**; labels NOT resolved automatically. |
| `preserve_non_conflicting` | **`125`** | **`219`** | Preserved; keep grouped by `camera_stem` if used later. |

### D. PlantSeg Eligibility (`234` Photos + `234` Original Grayscale Masks)

| Task / Category | Count | Details |
|---|---:|---|
| Leaf segmentation — `eligible_pending_threshold` | **`83`** | `45` beet + `38` rye (`not_applicable`: `151`). |
| Disease segmentation — `eligible_pending_threshold` | **`148`** | Eligible pending threshold finalization. |
| Disease segmentation — `eligible_provisional_representative` | **`1`** | `beet/sick_39` retained as provisional representative. |
| Disease segmentation — `hold_duplicate_inconsistent_mask` | **`1`** | `beet/sick_65` held (same MD5 as `sick_39`, IoU=`0.3174`). |
| Disease segmentation — `hold_empty_mask_unresolved` | **`1`** | `rye/sick_117` held (0 nonzero mask pixels on visibly symptomatic image). |
| Paired severity — `candidate_single_leaf_verify_visual` | **`22` rows (`11` pairs)** | Single-leaf beet pairs (100% disease inside leaf at diagnostic `>=128`); require visual verification before final severity eval. |
| Paired severity — `conditional_after_visual_review_sick_39_only` | **`2` rows (`1` pair)** | `beet/leaves/7` ↔ `beet/sick_39` (companion `sick_65` held). |
| Paired severity — `no_multi_leaf_scope_mismatch` | **`56` rows (`28` pairs)** | Excluded from raw paired severity ratios (multi-leaf disease mask vs single-leaf leaf mask). |
| Paired severity — `no_unpaired` / held | **`154` rows** | `152` unpaired (`5` beet leaves, `15` beet disease, `38` rye leaves, `95` rye disease) + `2` held (`sick_65`, `rye/sick_117`). |

### E. Class Imbalance Support Categories (`215` Original Classes; Zero Deleted)

| `support_category` | Rule | Original Classes |
|---|---|---:|
| `extremely_low` | `< 10` images | **`5`** |
| `low` | `10–49` images | **`48`** |
| `limited` | `50–99` images | **`47`** |
| `sufficient` | `>= 100` images | **`115`** |

### F. Domain Evaluation Roles (`dataset_source_roles.csv`)

- **`plantvillage` (`20,624`):** `source_domain_candidate` (lab-controlled; split strictly by `duplicate_group_id`).
- **`new_plant_diseases` (`69,953`):** `additional_classification_source_after_duplicate_grouping` (split strictly by `duplicate_group_id`).
- **`plantdoc` (`2,560`):** `external_domain_shift_evaluation_candidate` — strictly excluded from train/val (`allow_in_train = no`, `allow_in_val = no`, `unseen_disease_claim_allowed = no`).
- **`E:\Datasets\plant_seg` (`234` photos):** `segmentation_experiments` (distinct from Agri-Foundation's `10,983` classification-only `source='plantseg'` images).
- **`tomatoleaf` (`984`):** `hold_pending_conflict_resolution` (`183` conflicting stems / `765` images on hold).
- **`plantwild` (`11,942`), `plantseg_agri_subset` (`10,983`), `cassava` (`21,397`), `wheat` (`6,308`):** `auxiliary_*_review` (roles to be finalized before Phase 2; no unseen-disease claims from ordinary domain-shift evaluation).

---

## Remaining Unresolved Cases

1. **`23` `potentially_equivalent_review` classes** kept separate pending taxonomy review (including `wheat_wheat_bacterial_streak_(black_chaff)` which matches the base name of the 2 accepted `black_chaff_()` variants).
2. **`18` `crop_only_no_disease` classes (`4,838` images)** excluded from disease classification pending visual/source verification.
3. **`183` conflicting `tomatoleaf` `IMG_xxxx` stems (`765` images)** held pending manual visual verification.
4. **PlantSeg:** `beet/sick_65` (held duplicate), `rye/sick_117` (held empty mask on symptomatic photo), visual verification of the `11` candidate single-leaf beet severity pairs (plus `leaf_7`/`sick_39`), and **final mask threshold selection** (`64` vs `128` vs `192` — still not finalized).
5. **Auxiliary source roles** (`plantwild`, `plantseg_agri_subset`, `cassava`, `wheat`) and **cross-source perceptual duplicate checks** outside PV↔NPD (if those sources are later mixed into training/validation).
