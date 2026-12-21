# Phase 1.3 — Classification Label Mapping, Perceptual Duplicate & PlantSeg Eligibility Summary

All inspections were strictly **read-only** via `backend/config/dataset_config.py`. No original datasets, folders, labels, images, or masks were modified, merged, renamed, moved, deleted, or split.

## Deliverables

1. [canonical_label_mapping_proposal.csv](file:///c:/Users/nagad/OneDrive/Desktop/Major_Project/documentation/phase1_audit/canonical_label_mapping_proposal.csv) — All `215` original classes mapped to `170` proposed canonical classes (`requires_manual_confirmation` flagged explicitly).
2. [perceptual_duplicate_audit.csv](file:///c:/Users/nagad/OneDrive/Desktop/Major_Project/documentation/phase1_audit/perceptual_duplicate_audit.csv) — `349` verified candidate & control image pairs with MD5 status, D4 transform, `dHash` distance, aligned Pearson `r`, and RGB `MAD`.
3. [perceptual_duplicate_contact_sheet.png](file:///c:/Users/nagad/OneDrive/Desktop/Major_Project/documentation/phase1_audit/agri/perceptual_duplicate_contact_sheet.png) — Side-by-side visual confirmation of suspected D4-transformed duplicates and control pairs.
4. [plantseg_eligibility_proposal.csv](file:///c:/Users/nagad/OneDrive/Desktop/Major_Project/documentation/phase1_audit/plantseg_eligibility_proposal.csv) — All `234` PlantSeg image/mask records with separate task eligibility, EXIF flags, duplicate/empty-mask status, and paired severity suitability.

---

## A. Canonical Label Mapping Proposal (Confirmed vs. Proposed)

- **Original classes:** `215` → **Proposed unique canonical classes:** `170`
- **`label_status` breakdown:**
  - `distinct_keep_separate`: **`95`** *(unique biological classes; crop recovered cleanly from leading token for `crop='unknown'` rows)*
  - `confirmed_equivalent`: **`79`** *(punctuation, hyphen, plural, repeated crop prefix, `()`/`_bing`/`_copy` variants — **confirmed** naming splits, awaiting your merge approval)*
  - `potentially_equivalent_review`: **`23`** *(coarser or taxon-ambiguous labels such as `cherry_(including_sour)_*`, `apple_rust` vs `apple_cedar_rust`, `corn_blight`/`corn_rust`/`corn_gray_spot`, `pepper_bell_spot`, `tomato_black_spot`, `tomato_yellow_virus`, `wheat_wheat_rust`, `orange_haunglongbing` vs `citrus_greening_disease`)*
  - `crop_only_no_disease`: **`18`** *(18 folders, 4,838 images — healthy/diseased status NOT recoverable from metadata)*
- **Manual confirmation required:** `yes` = **`120`**, `no` = **`95`**.

---

## B. Perceptual Duplicate Investigation (**Critical Finding — Confirmed!**)

### 1. `plantvillage` ↔ `new_plant_diseases` (ALL 14 Overlapping Classes Checked)

- **Total images checked:** `18,497` `plantvillage` vs `17,030` `new_plant_diseases`.
- **Total `plantvillage` images with a D4-aligned `new_plant_diseases` match at `d <= 4`:** **`5,949 / 18,497` (`32.2%`)** — of which **only `88` are identity (`id`)**, while **`5,861` are rotated/flipped copies** (predominantly **`rot180`**, plus **`flip_lr`** in `tomato_late_blight`!).
- **Why exact MD5 missed them (`0` matches in Phase 1.2):** `new_plant_diseases` stores **rotated/flipped/re-saved versions** of `plantvillage` images (`md5_equal = False`, yet visually **`r = 1.000`, `MAD = 0.0`** after D4 alignment!).
- **Total matches at `d <= 8`:** `8,806` (`d <= 12`: `15,332`).
- **Implication:** **Random splitting across `plantvillage` and `new_plant_diseases` would cause massive train/val/test leakage!** Deduplicating by D4-invariant perceptual hash (or keeping `new_plant_diseases` vs `plantvillage` strictly separated/grouped) is essential before splitting.

| Group | `A` imgs | `B` imgs | `A` w/ `d<=4` | `id`-only `d<=4` | `A` w/ `d<=8` | min `d` | med `d` | max `r` (sampled) | Dominant D4 transforms (`d<=4`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `PV_vs_NPD_pepper_bacterial_spot` | 997 | 1,394 | **698** (70.0%) | 0 | 718 | 0 | 0.0 | 1.000 | `rot180:696`, `flip_ud:2` |
| `PV_vs_NPD_pepper_healthy` | 1,478 | 1,008 | **257** (17.4%) | 1 | 420 | 0 | 10.0 | 1.000 | `rot180:255`, `id:1`, `flip_lr:1` |
| `PV_vs_NPD_potato_early_blight` | 1,000 | 1,424 | **713** (71.3%) | 0 | 736 | 0 | 0.0 | 1.000 | `rot180:712`, `flip_ud:1` |
| `PV_vs_NPD_potato_healthy` | 152 | 2,128 | **152** (100.0%) | 0 | 152 | 0 | 0.0 | 1.000 | `rot180:152` |
| `PV_vs_NPD_potato_late_blight` | 1,000 | 1,424 | **713** (71.3%) | 0 | 781 | 0 | 0.0 | 1.000 | `rot180:711`, `flip_ud:1`, `transpose:1` |
| `PV_vs_NPD_tomato_early_blight` | 1,000 | 1,400 | **701** (70.1%) | 0 | 771 | 0 | 0.0 | 1.000 | `rot180:701` |
| `PV_vs_NPD_tomato_healthy` | 1,585 | 816 | **210** (13.2%) | 0 | 368 | 0 | 11.0 | 1.000 | `rot180:208`, `flip_lr:1`, `flip_ud:1` |
| `PV_vs_NPD_tomato_late_blight` | 1,901 | 404 | **435** (22.9%) | 5 | 656 | 0 | 11.0 | 1.000 | `flip_lr:414`, `rot180:6`, `id:5` |
| `PV_vs_NPD_tomato_mold` | 952 | 1,400 | **705** (74.1%) | 0 | 789 | 0 | 0.0 | 1.000 | `rot180:702`, `transverse:2`, `flip_ud:1` |
| `PV_vs_NPD_tomato_mosaic_virus` | 373 | 1,865 | **373** (100.0%) | 0 | 373 | 0 | 0.0 | 1.000 | `rot180:373` |
| `PV_vs_NPD_tomato_septoria_spot` | 1,771 | 410 | **206** (11.6%) | 0 | 297 | 0 | 12.0 | 1.000 | `rot180:206` |
| `PV_vs_NPD_tomato_spider_mites` | 1,676 | 500 | **276** (16.5%) | 1 | 840 | 0 | 8.0 | 1.000 | `rot180:266`, `flip_ud:8`, `id:1` |
| `PV_vs_NPD_tomato_target_spot` | 1,404 | 880 | **222** (15.8%) | 0 | 503 | 0 | 10.0 | 1.000 | `rot180:221`, `flip_lr:1` |
| `PV_vs_NPD_tomato_yellow_curl_virus` | 3,208 | 1,977 | **288** (9.0%) | 81 | 1,402 | 1 | 9.0 | 0.835 | `flip_lr:86`, `id:81`, `rot180:45` |
| `PD_vs_PV_tomato_early_blight` | 88 | 1,000 | **0** (0.0%) | 0 | 0 | 9 | 17.0 | 0.612 | — |
| `PD_vs_PV_potato_early_blight` | 115 | 1,000 | **0** (0.0%) | 0 | 0 | 10 | 15.0 | 0.344 | — |

### 2. Visual Verification & Distinguishing True Duplicates from Similar Leaves

In [perceptual_duplicate_contact_sheet.png](file:///c:/Users/nagad/OneDrive/Desktop/Major_Project/documentation/phase1_audit/agri/perceptual_duplicate_contact_sheet.png):
- **Confirmed rotated/flipped visual duplicates:** e.g., `PV_vs_NPD_pepper_bacterial_spot`, `pepper_healthy`, `potato_early_blight`, `potato_healthy`, `potato_late_blight`, `tomato_early_blight`, `tomato_healthy`, `tomato_late_blight` (`flip_lr`), `tomato_mold`, `tomato_mosaic_virus`, `tomato_septoria_spot` all show **`d=0`, `r=1.000`, `MAD=0.0`, `md5==False`**.
- **Merely similar / control pair:** `PV_vs_NPD_pepper_bacterial_spot` control (`d=11`, `d4=rot90`, `r=0.496`, `MAD=36.9`) clearly shows two different leaves.
- **CSV pair classifications (`349` sampled rows):** {'likely_rotated_or_flipped_aug_dup': 260, 'visually_similar_different_leaf': 52, 'moderately_similar_review': 12, 'likely_exact_visual_or_recompressed_dup': 18, 'likely_cropped_or_color_aug_dup': 7}.
- **Domain independence (`plantdoc` vs `plantvillage`):** `0` matches at `d<=4` or `d<=8` on both `tomato_early_blight` and `potato_early_blight` (`min_d=9/10`, `max_r=0.612/0.344`), confirming `plantdoc` is a genuinely distinct out-of-domain evaluation source.

### 3. `tomatoleaf` Within-Source Stem & Label-Conflict Discovery (**Confirmed!**)

- Total images: **`984`** across only **`308`** unique `IMG_xxxx` camera stems.
- Stems with `>1` image: **`216`**.
- **Stems appearing across multiple conflicting labels:** **`183`** (e.g., `IMG_0216` labeled both `tomato_healthy` and `tomato_late_blight`; `IMG_0229` labeled both `tomato_healthy` and `tomato_bacterial_spot`; `IMG_0231` labeled both `tomato_healthy` and `tomato_black_spot`!).
- Identity `dHash <= 6` pairs inside `tomatoleaf`: **`2,354`**.
- *Note:* No images were deleted or excluded. Group `tomatoleaf` strictly by `IMG_xxxx` stem and visually inspect conflicting stems before trusting `tomatoleaf` labels.

---

## C. PlantSeg Eligibility Proposal (`234` Rows)

- **`leaf_seg_eligibility`:** `eligible_pending_threshold` = **`83`** (`45` beet + `38` rye), `not_applicable` = `151`.
- **`disease_seg_eligibility`:** `eligible_pending_threshold` = **`148`**, `hold_duplicate_inconsistent_mask` = **`2`** (`beet/sick_39`, `beet/sick_65`), `hold_empty_mask_unresolved` = **`1`** (`rye/sick_117`), `not_applicable` = `83`.
- **`paired_severity_eval_eligible`:**
  - `candidate_single_leaf_review`: **`22`** rows (`11` unique beet leaf+disease pairs where `100%` of disease pixels fall inside the leaf mask at diagnostic `>=128`).
  - `conditional_resolve_duplicate_annotation`: **`3`** rows (`beet/leaves/7`, `sick_39`, `sick_65`).
  - `no_multi_leaf_scope_mismatch`: **`56`** rows (`28` unique beet pairs where disease mask extends outside single leaf mask).
  - `no_unpaired`: **`153`** rows (`5` unmatched beet leaves, `15` unmatched beet disease, `38` rye leaves, `95` rye disease).
- **EXIF transpose:** Always required when `exif_orientation` is not `None`/`0`/`1`; `44/44` raw dimension mismatches resolve identically.
- **Mask threshold:** Intentionally **not finalized** yet.

---

## Decisions Requiring Your Confirmation Before Phase 1.4 (Manifest Generation)

1. **Approve canonical label merges (`79` `confirmed_equivalent` rows)** and resolve the **`23` `potentially_equivalent_review` rows** (especially `cherry_(including_sour)_*`, `apple_rust` vs `apple_cedar_rust`, `corn_blight`/`corn_rust`/`corn_gray_spot`, `pepper_bell_spot`, `tomato_black_spot`, `tomato_yellow_virus`, `wheat_wheat_rust`, and `orange_haunglongbing` vs `citrus_greening_disease`).
2. **Decide policy for the `18` `crop_only_no_disease` folders (`4,838` images):** exclude from disease classification until visually audited, or inspect representative samples first.
3. **Decide deduplication policy for `plantvillage` ↔ `new_plant_diseases`:**
   - Recommended: run full D4-invariant perceptual deduplication (or group-cluster matching pairs across **all** overlapping classes + check `tomato_yellow_curl_virus` closer) so rotated/flipped copies NEVER span train/val/test, and verify whether `new_plant_diseases` itself contains internal rotated copies of PlantVillage classes like `apple_*`/`grape_*`!
4. **Decide policy for `tomatoleaf` (`984` images, `183` multi-label `IMG_xxxx` stems):** exclude/quarantine conflicting stems until visually inspected (or audit sample pairs from `IMG_0216`, `IMG_0229`, `IMG_0231` to see if Roboflow variants are mislabeled vs. cropped/re-annotated).
5. **Confirm PlantSeg decisions:**
   - Whether `E:\Datasets\plant_seg` (`beet`/`rye`) is sufficient as the segmentation dataset or if another multi-crop dataset will be added.
   - How to handle `beet/sick_39` vs `sick_65` (recommend keeping `sick_39`, holding `sick_65`).
   - How to handle `rye/sick_117` (recommend excluding until re-annotated).
   - Which **mask binarization threshold** to lock in (e.g., `>=128`, after considering the `±7.6%–7.9%` area sensitivity on small rye lesions).
   - Confirm that the `11` unique single-leaf beet pairs are acceptable candidates for paired severity-ratio evaluation (never using the `28` multi-leaf scope-mismatched pairs for raw `disease_px / leaf_px`).
6. **Confirm class-imbalance / open-set strategy** for classes with `<10`, `<50`, or `<100` images (and which sources act as **in-domain** vs **out-of-domain** evaluation sets — e.g., `plantvillage` lab vs `plantdoc` / `plantwild` in-the-wild).
