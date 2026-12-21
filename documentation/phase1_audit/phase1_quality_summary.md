# Phase 1.2 — Combined Dataset Quality Verification Summary

This summary consolidates the read-only quality verification audits for **PlantSeg** and **Agri-Foundation-145k**, conducted strictly through paths imported from `backend/config/dataset_config.py`. No original dataset files were modified, copied, renamed, merged, deleted, or split.

Detailed audit reports:
- [plantseg_quality_audit.md](file:///c:/Users/nagad/OneDrive/Desktop/Major_Project/documentation/phase1_audit/plantseg_quality_audit.md)
- [agri_classification_audit.md](file:///c:/Users/nagad/OneDrive/Desktop/Major_Project/documentation/phase1_audit/agri_classification_audit.md)

Visual artifacts:
- PlantSeg Beet overlays & contact sheets: [contact_sheet_1.png](file:///c:/Users/nagad/OneDrive/Desktop/Major_Project/documentation/phase1_audit/plantseg/beet_overlays/contact_sheet_1.png), [contact_sheet_2.png](file:///c:/Users/nagad/OneDrive/Desktop/Major_Project/documentation/phase1_audit/plantseg/beet_overlays/contact_sheet_2.png), [contact_sheet_3.png](file:///c:/Users/nagad/OneDrive/Desktop/Major_Project/documentation/phase1_audit/plantseg/beet_overlays/contact_sheet_3.png)
- EXIF alignment proof: [exif_alignment_check.png](file:///c:/Users/nagad/OneDrive/Desktop/Major_Project/documentation/phase1_audit/plantseg/exif_alignment_check.png)
- Rye empty mask: [rye_sick_117.png](file:///c:/Users/nagad/OneDrive/Desktop/Major_Project/documentation/phase1_audit/plantseg/rye_sick_117.png)
- Beet duplicate comparison: [beet_sick39_vs_sick65.png](file:///c:/Users/nagad/OneDrive/Desktop/Major_Project/documentation/phase1_audit/plantseg/beet_sick39_vs_sick65.png)
- Mask threshold comparison: [mask_threshold_comparison.png](file:///c:/Users/nagad/OneDrive/Desktop/Major_Project/documentation/phase1_audit/plantseg/mask_threshold_comparison.png)
- Agri-Foundation class distribution: [class_distribution.png](file:///c:/Users/nagad/OneDrive/Desktop/Major_Project/documentation/phase1_audit/agri/class_distribution.png)

---

## Findings Matrix

| Dataset | Finding | Classification | Key Evidence |
|---|---|---|---|
| **PlantSeg** | EXIF transpose aligns all RGB images & masks accurately | **`Verified`** | `41/41` matched beet pairs + `44/44` dataset-wide raw `(W, H)` mismatches aligned; visual contours verified |
| **PlantSeg** | Beet images & masks are spatially well-aligned | **`Verified`** | All 41 overlay panels inspected across 3 contact sheets; leaf and lesion contours land accurately |
| **PlantSeg** | Beet disease masks exceed/lie outside leaf masks due to **single-leaf vs. multi-leaf scope** | **`Potential issue`** | `28/41` pairs have `dis_in_leaf < 100%`; `leaf_37`/`sick_29` (`767.5%` ratio, `12.1%` in-leaf) & `leaf_14`/`sick_15` (`112.5%`, `75.4%`) |
| **PlantSeg** | `beet/disease_segmentation` `sick_39` & `sick_65` are duplicate photos with inconsistent masks | **`Verified`** | Identical MD5 (also `beet/leaves/7`); `108,573` vs `61,339` px at `>=128`; **IoU = `0.3174`** |
| **PlantSeg** | Rye leaf & disease sets are completely disjoint | **`Verified`** | `0` stem matches, `0` MD5 matches, min `dHash` distance = `17`; distinct camera batches (`EOS 80D` 2017 vs `E-400` 2009) |
| **PlantSeg** | `rye/disease_segmentation/masks/sick_117.png` is empty on a visibly symptomatic image | **`Unresolved`** | `min=max=nonzero=0`, yet photo shows rusted/yellowed rye blades (likely missing annotation, cause unconfirmed) |
| **PlantSeg** | Mask binarization threshold significantly affects small disease masks | **`Verified`** | Large leaf masks shift `< ±0.5%` across `1..254`; small/fragmented `rye/disease/sick_98` shifts **`±7.6%–7.9%`** (`15.64%` band) |
| **PlantSeg** | Dataset covers only `beet` & `rye` and differs from Agri-Foundation's `source='plantseg'` | **`Unresolved`** | `234` photos (`beet`/`rye`) vs `10,983` Agri-Foundation `plantseg` rows (`0` `beet`/`rye` labels) |
| **Agri-Found.** | `40` normalized duplicate-label clusters + malformed `()` / `_bing` / `_copy` leftovers | **`Verified`** | E.g., `pepper_,_bell_*` vs `pepper_bell_*`, `tomato_spider_mites_*` (3), `wheat_*` (3+3), `cabbage_..._bing_-_copy` (`1`); note `haunglongbing` is **not** a Bing scrape |
| **Agri-Found.** | `cherry_(including_sour)_*`, `corn_blight`/`corn_rust`, `pepper_bell_spot` equivalence | **`Potential issue`** | Likely partial/coarser overlap; requires biological/taxonomy confirmation before merging |
| **Agri-Found.** | `12,197` `crop='unknown'` rows all originate from `plantwild` (`6,159`) & `plantseg` (`6,038`) | **`Verified`** | Crop token is deterministically recoverable from `label` |
| **Agri-Found.** | `18` crop-only folders (`4,838` images) lack healthy/disease status | **`Unresolved`** | `17` `plantwild` + `1` `plantdoc`/`plantwild` (`pepper_bell`); metadata repeats crop name only |
| **Agri-Found.** | Extreme long-tail class imbalance | **`Verified`** | Range `1` to `13,158` (`median=112`, `mean=673.26`); `5` classes `<10`, `53` `<50`, `100` `<100` |
| **Agri-Found.** | Exact MD5 overlap `new_plant_diseases` vs `plantvillage` | **`Verified`** | **`0`** exact byte-identical cross-source matches; `0` within-`plantvillage` exact MD5 duplicates |
| **Agri-Found.** | Near-duplicate / augmented cross-source leakage (`new_plant_diseases` ↔ `plantvillage`) | **`Potential issue`** | Not ruled out by exact MD5; check perceptual hashes / embeddings before splitting |
| **Agri-Found.** | Original `tomatoleaf` train/test path tokens are unusable as splits | **`Verified`** | `717` unsplit (`healthy`), `261` train, `6` test (`0` val, `0` healthy in test); `.rf.` Roboflow variants share `IMG_xxxx` stems across folders |

---

## Recommendations for Next Stage (Dataset Preparation & Manifest Design)

1. **Confirm Project Taxonomy & Scope First (Before Writing Cleaning Rules)**
   - Decide whether `E:\Datasets\plant_seg` (`beet`/`rye` only) is the intended segmentation source, or whether a broader multi-crop leaf/lesion segmentation dataset should also be acquired/integrated.
   - Define the **canonical label-mapping table** (JSON/CSV manifest mapping — *never* renaming raw folders on disk!) covering the 40 verified naming-split clusters, malformed wheat/bing/copy folders, and deciding how to treat the 18 crop-only folders (exclude until verified vs. inspect samples).
   - Define which crops/classes belong in the **primary classification taxonomy** vs. **in-domain / out-of-domain / open-set** evaluation subsets (leveraging `source` provenance: e.g., `plantvillage` vs. `plantdoc` / `plantwild`).

2. **Safe Preprocessing & Manifest Rules (Read-Only on Raw Data)**
   - **PlantSeg:**
     - Always run `ImageOps.exif_transpose()` on RGB photos (never on masks) before pairing or resizing.
     - Group splits by **image MD5** so `beet/leaves/7`, `sick_39`, and `sick_65` never leak across splits; exclude or resolve `sick_65` (incomplete duplicate) and `rye/disease/sick_117` (empty mask on symptomatic photo).
     - Do **not** compute raw ground-truth `disease_px / leaf_px` on multi-leaf beet pairs where `leaves_segmentation` covers only one leaf; restrict paired ground-truth severity verification to single-leaf pairs or run a consistent leaf-scope rule/model.
     - Select and document a **single mask binarization threshold** (note `>=128` is standard, and run a sensitivity check on small rye lesions!).
     - Train **leaf segmentation** and **disease segmentation** as separate models/tasks (since rye has no paired masks, and beet only has 40 matched images — plan careful k-fold or stratified split + high-resolution tiling/resizing).
   - **Agri-Foundation-145k:**
     - Ignore `.cache/huggingface/` completely when building manifests under `backend/datasets/manifests/`.
     - Convert the 2 `RGBA` PNG images to `RGB` in the DataLoader.
     - Group `tomatoleaf` images by original `IMG_xxxx` camera stem to prevent `.rf.<hash>` augmentation leakage, and discard the incomplete original `tomatoleaf` `/train/`/`/test/` tokens.
     - Run a **perceptual-hash (pHash/dHash) / embedding similarity** check across `new_plant_diseases` and `plantvillage` (and within `new_plant_diseases`) before creating final stratified train/val/test splits.
     - Handle extreme class imbalance via minimum-sample thresholds for the supervised head (or routing rare/unknown classes to open-set / few-shot evaluation) rather than silently deleting minority folders.
