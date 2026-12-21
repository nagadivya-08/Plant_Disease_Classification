# Phase 1.1 — Dataset Structure and Content Inspection Summary

All paths were imported dynamically from `backend/config/dataset_config.py`. Inspection was strictly **read-only**; no original files were modified, copied, or moved.

Detailed reports:
- [agri_foundation_inspection.txt](file:///c:/Users/nagad/OneDrive/Desktop/Major_Project/documentation/agri_foundation_inspection.txt)
- [plantseg_inspection.txt](file:///c:/Users/nagad/OneDrive/Desktop/Major_Project/documentation/plantseg_inspection.txt)

---

## Key Statistics

| Metric | Agri-Foundation-145k | PlantSeg |
|---|---|---|
| **Path (`dataset_config.py`)** | `E:\Datasets\agri_foundation_v1` | `E:\Datasets\plant_seg` |
| **Total Size** | 9.72 GB | 857.80 MB |
| **Total Directories** | 435 | 14 |
| **Total Files** | 289,507 *(144,754 are HF `.cache/`)* | 468 *(234 `.jpg` + 234 `.png`)* |
| **Image Files** | 144,751 *(144,747 `.jpg`, 4 `.png`)* | 234 raw photos + 234 mask PNGs |
| **Metadata Files** | `metadata.csv` (144,751 rows), `README.md` | None |
| **Classes / Species** | 215 class folders (17 crops + `unknown`) | 2 species (`beet`, `rye`) |
| **Existing Splits** | None | None |
| **Segmentation Masks** | None | 83 leaf masks + 151 disease masks |
| **Severity Labels** | None | None |
| **Inaccessible Paths** | 0 | 0 |

---

## Major Findings

### 1. Agri-Foundation-145k (`backend/config/dataset_config.py` → `AGRI_DATASET_PATH`)
- **Structure:** Clean `data/<class>/<source>_image-*.jpg` ImageFolder layout with 215 class directories and matching `metadata.csv` (144,751 rows; columns: `filename`, `label`, `crop`, `disease`, `source`, `path`, `release_path`).
- **Sources (8):** `new_plant_diseases` (69,953), `cassava` (21,397), `plantvillage` (20,624), `plantwild` (11,942), `plantseg` (10,983), `wheat` (6,308), `plantdoc` (2,560), `tomatoleaf` (984). Useful for **domain adaptation** (lab vs. in-the-wild).
- **Cache overhead:** `.cache/huggingface/` holds **144,754 files** (144,753 `.metadata` + 1 `.gitignore`) and must be ignored when building manifests.
- **No masks / no splits / no severity labels:** Classification-only dataset.

### 2. PlantSeg (`backend/config/dataset_config.py` → `PLANTSEG_DATASET_PATH`)
- **Structure:** Two species (`beet`, `rye`), each split into `leaves_segmentation/{images,masks}` and `disease_segmentation/{images,masks}`:
  - `beet`: 45 leaf pairs + 56 disease pairs
  - `rye`: 38 leaf pairs + 95 disease pairs
- **Both mask types present:** Single-channel `L` (`uint8`) PNGs. Representative RGB/component analysis is consistent with leaf masks (large single/dual regions) and disease masks (smaller/fragmented, often warmer/browner spots).
- **Not strictly binary:** Masks have anti-aliased edge pixels in `1..254` (typically <0.4% of frame area).
- **EXIF orientation mismatch:** 44 of 234 image/mask pairs have swapped raw `(W, H)` dimensions; **100% (44/44)** match after `ImageOps.exif_transpose()` on the RGB photo.
- **Cross-task pairing:**
  - `beet`: **0** stem matches, **but 40 unique MD5-identical images** (41 pairs) exist in both folders.
  - `rye`: **0** stem matches and **0** MD5 matches (completely disjoint).

---

## Uncertainties & Issues Requiring Manual Verification

1. **Agri-Foundation class name duplication / noise:** Multiple overlapping class folders exist (e.g., `pepper_,_bell_*` vs `pepper_bell_*`, `cherry_(including_sour)_*` vs `cherry_*`, `tomato_spider_mites_*` variants, `wheat_wheat_*` variants, `*_bing` leftovers, and 18 crop-only folders such as `banana`, `basil`, `rice` with no disease/healthy indicator).
2. **Agri-Foundation `crop='unknown'`:** 12,197 rows lack a parsed crop name (includes `plantseg` entries with `_baidu` suffixes).
3. **Agri-Foundation extreme class imbalance:** Class counts range from **1** (`cabbage_cabbage_black_rot_bing_-_copy`) to **13,158** (`cassava_mosaic_disease`).
4. **Agri-Foundation RGBA images:** 2 of the 4 `.png` files are `RGBA` (`plantvillage_image-00709.png`, `plantdoc_image-00135.png`).
5. **Two different "PlantSeg" datasets:** `E:\Datasets\plant_seg` contains only `beet` and `rye`, while Agri-Foundation's `source='plantseg'` (10,983 images, 121 labels) has **zero** `beet`/`rye` labels. Confirm whether `E:\Datasets\plant_seg` is the intended segmentation dataset.
6. **Beet disease masks outside / exceeding leaf masks:** Across the 41 MD5-matched beet pairs, `%` of disease pixels inside the leaf mask ranges from **7.00% to 100.00%** (median 92.55%), and `disease_px / leaf_px` reaches **767.50%**. Visually verify overlay images before computing any severity ratios.
7. **Empty mask in rye:** `rye/disease_segmentation/masks/sick_117.png` has 0 foreground pixels. Confirm whether this is a healthy leaf or a missing mask.
8. **Duplicate beet image with different masks:** `beet/disease_segmentation` `sick_39` and `sick_65` share the exact same JPG MD5 but have different masks (108,573 vs 61,339 foreground px at `>=128`).
9. **No ground-truth paired leaf+disease masks for rye** (0 overlap) and **very small segmentation dataset size** (only 2 crops, 234 total photos, no disease-type labels or README).
10. **High resolution (up to 6000×4000) & no pre-defined splits** in either dataset (note: 267 `tomatoleaf` rows retain `/train/` or `/test/` substrings in source `path` metadata only).
11. **Possible cross-source leakage** between `new_plant_diseases` and `plantvillage` inside Agri-Foundation should be double-checked when constructing splits.
