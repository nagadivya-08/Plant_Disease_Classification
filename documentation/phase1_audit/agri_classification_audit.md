# Phase 1.2 — Agri-Foundation-145k Classification Label Audit

- **Dataset Path (`backend/config/dataset_config.py` → `AGRI_DATASET_PATH`):** `E:\Datasets\agri_foundation_v1`
- **Mode:** Read-only audit (no classes renamed, merged, deleted, moved, or split).
- **Class Distribution Chart:** [class_distribution.png](file:///c:/Users/nagad/OneDrive/Desktop/Major_Project/documentation/phase1_audit/agri/class_distribution.png)
- **Finding Classifications:** Every finding is tagged as **`Verified`**, **`Potential issue`**, or **`Unresolved`**.

---

## 1. Class-Name Inconsistencies (Do NOT Merge Automatically)

Automated token normalization detected **40 normalized duplicate-label clusters** across the 215 folders, plus several near-match variants with word-order or punctuation differences.

### Focused Group Assessment

| Group | Folders & Counts | Source Breakdown | Assessment | Status |
|---|---|---|---|---|
| **Pepper (bell)** | `pepper_,_bell_bacterial_spot` (`1,394`), `pepper_bell_bacterial_spot` (`997`), `pepper_bell_bell_bacterial_spot` (`70`) | `new_plant_diseases`, `plantvillage`, `plantseg` | Genuinely equivalent biological class (punctuation/repeated token `bell_bell` differences). | `Verified` (naming split) |
| **Pepper (bell healthy)** | `pepper_,_bell_healthy` (`1,008`), `pepper_bell_healthy` (`1,478`) | `new_plant_diseases`, `plantvillage` | Genuinely equivalent biological class (comma artifact `_,_`). | `Verified` (naming split) |
| **Pepper (other)** | `pepper_bell` (`295`), `pepper_bell_spot` (`182`), `pepper_bell_bell_blossom_end_rot` (`109`), `pepper_bell_bell_frogeye_spot` (`29`), `pepper_bell_bell_powdery_mildew` (`27`) | `plantdoc`, `plantwild`, `plantseg` | `pepper_bell` lacks disease/healthy status; `pepper_bell_spot` may overlap `bacterial_spot` or `frogeye_spot` — do NOT auto-merge. | `Unresolved` |
| **Cherry** | `cherry_(including_sour)_healthy` (`2,282`) vs `cherry_healthy` (`338`); `cherry_(including_sour)_powdery_mildew` (`2,104`) vs `cherry_powdery_mildew` (`108`) | `new_plant_diseases` vs `plantdoc`/`plantwild`/`plantseg` | Likely equivalent classes separated by `(including_sour)` suffix. `cherry_spot` (`225`) is distinct. | `Potential issue` (confirm sour vs sweet cherry taxonomy) |
| **Tomato spider mites** | `tomato_spider_mites_two-spotted_spider_mite` (`500`), `tomato_spider_mites_two_spotted_spider_mite` (`1,676`), `tomato_two_spotted_spider_mites` (`2`) | `new_plant_diseases`, `plantvillage`, `plantdoc` | Genuinely equivalent biological class (hyphen/plural/token order differences). | `Verified` (naming split) |
| **Wheat** | `wheat_wheat_bacterial_streak_(black_chaff)` (`73`), `..._black_chaff_()` (`26`), `...black_chaff_()` (`16`); `wheat_wheat_septoria_blotch` (`79`), `..._blotch_()` (`106`), `...septoria_()` (`16`) | `plantseg` | Same two diseases fragmented into 3 folders each by malformed `()` suffixes. Also distinct: `wheat_blackpoint` (`1,303`), `wheat_fusariumfootrot` (`1,248`), `wheat_healthyleaf` (`1,250`), `wheat_leafblight` (`1,336`), `wheat_wheatblast` (`1,171`), `wheat_wheat_head_scab` (`279`), `wheat_wheat_loose_smut` (`191`), `wheat_wheat_powdery_mildew` (`262`), `wheat_wheat_rust` (`128`), `wheat_wheat_stem_rust` (`140`), `wheat_wheat_stripe_rust` (`328`). Verify whether `wheat_wheat_rust` overlaps stem/stripe rust. | `Verified` (malformed splits) / `Unresolved` (`wheat_rust` overlap) |
| **`*_bing` / `*_copy` leftovers** | `cabbage_cabbage_black_rot_bing_-_copy` (`1`), `carrot_carrot_cercospora_blight_bing` (`17`), `peach_rust_bing` (`8`) | `plantseg` | Search-engine suffix artifacts. `cabbage_cabbage_black_rot_bing_-_copy` (`1`) matches `cabbage_cabbage_black_rot` (`122`). **Note:** `orange_haunglongbing_(citrus_greening)` (`2,513`) is *Huanglongbing* (disease name), **NOT** a Bing scrape! | `Verified` |
| **Corn** | `corn_(maize)_healthy` (`2,324`) vs `corn_healthy` (`156`); `corn_(maize)_northern_blight` (`2,385`) vs `corn_northern_blight` (`208`); `corn_(maize)_cercospora_spot_gray_spot` (`2,052`) vs `corn_gray_spot` (`260`); `corn_(maize)_common_rust` (`2,384`) vs `corn_rust` (`342`) vs `corn_blight` (`189`) | `new_plant_diseases` vs `plantdoc`/`plantseg`/`plantwild` | `healthy` and `northern_blight` pairs are equivalent (`(maize)` suffix). `corn_blight` and `corn_rust` are coarser labels that may mix subtypes — do NOT auto-merge blindly. | `Verified` / `Potential issue` |
| **Zucchini** | `zucchini_yellow_mosaic_virus` (`83`) vs `zucchini_zucchini_yellow_mosaic_virus` (`95`) | `plantwild` vs `plantseg` | Genuinely equivalent (repeated crop prefix `zucchini_zucchini`). | `Verified` (naming split) |

### Complete List of 40 Normalized Equivalent-Token Clusters

| Normalized Key | Matching Folders (`count`) |
|---|---|
| `banana_panama_disease` | `banana_banana_panama_disease` (63), `banana_panama_disease` (149) |
| `basil_downy_mildew` | `basil_basil_downy_mildew` (63), `basil_downy_mildew` (23) |
| `bean_halo_blight` | `bean_bean_halo_blight` (56), `bean_halo_blight` (56) |
| `bean_mosaic_virus` | `bean_bean_mosaic_virus` (57), `bean_mosaic_virus` (64) |
| `bean_rust` | `bean_bean_rust` (114), `bean_rust` (46) |
| `broccoli_downy_mildew` | `broccoli_broccoli_downy_mildew` (29), `broccoli_downy_mildew` (36) |
| `cabbage_alternaria_spot` | `cabbage_alternaria_spot` (64), `cabbage_cabbage_alternaria_spot` (56) |
| `cabbage_black_rot` | `cabbage_cabbage_black_rot` (122), `cabbage_cabbage_black_rot_bing_-_copy` (1) |
| `carrot_cavity_spot` | `carrot_carrot_cavity_spot` (72), `carrot_cavity_spot` (2) |
| `cauliflower_alternaria_spot` | `cauliflower_alternaria_spot` (37), `cauliflower_cauliflower_alternaria_spot` (45) |
| `celery_anthracnose` | `celery_anthracnose` (15), `celery_celery_anthracnose` (29) |
| `celery_early_blight` | `celery_celery_early_blight` (36), `celery_early_blight` (16) |
| `cherry_healthy` | `cherry_(including_sour)_healthy` (2,282), `cherry_healthy` (338) |
| `cherry_powdery_mildew` | `cherry_(including_sour)_powdery_mildew` (2,104), `cherry_powdery_mildew` (108) |
| `citrus_canker` | `citrus_canker` (140), `citrus_citrus_canker` (388) |
| `citrus_greening_disease` | `citrus_citrus_greening_disease` (133), `citrus_greening_disease` (104) |
| `coffee_rust` | `coffee_coffee_rust` (159), `coffee_rust` (28) |
| `corn_healthy` | `corn_(maize)_healthy` (2,324), `corn_healthy` (156) |
| `corn_northern_blight` | `corn_(maize)_northern_blight` (2,385), `corn_northern_blight` (208) |
| `cucumber_angular_spot` | `cucumber_angular_spot` (68), `cucumber_cucumber_angular_spot` (182) |
| `cucumber_bacterial_wilt` | `cucumber_bacterial_wilt` (35), `cucumber_cucumber_bacterial_wilt` (108) |
| `cucumber_powdery_mildew` | `cucumber_cucumber_powdery_mildew` (185), `cucumber_powdery_mildew` (44) |
| `eggplant_cercospora_spot` | `eggplant_cercospora_spot` (23), `eggplant_eggplant_cercospora_spot` (57) |
| `garlic_blight` | `garlic_blight` (53), `garlic_garlic_blight` (92) |
| `garlic_rust` | `garlic_garlic_rust` (106), `garlic_rust` (46) |
| `ginger_sheath_blight` | `ginger_ginger_sheath_blight` (66), `ginger_sheath_blight` (19) |
| `ginger_spot` | `ginger_ginger_spot` (25), `ginger_spot` (55) |
| `grape_vine_roll_disease` | `grape_vine_roll_disease` (67), `grape_vine_vine_roll_disease` (71) |
| `lettuce_downy_mildew` | `lettuce_downy_mildew` (31), `lettuce_lettuce_downy_mildew` (82) |
| `lettuce_mosaic_virus` | `lettuce_lettuce_mosaic_virus` (39), `lettuce_mosaic_virus` (52) |
| `maple_tar_spot` | `maple_maple_tar_spot` (113), `maple_tar_spot` (25) |
| `pepper_bell_bacterial_spot` | `pepper_,_bell_bacterial_spot` (1,394), `pepper_bell_bacterial_spot` (997), `pepper_bell_bell_bacterial_spot` (70) |
| `pepper_bell_healthy` | `pepper_,_bell_healthy` (1,008), `pepper_bell_healthy` (1,478) |
| `plum_pocket_disease` | `plum_plum_pocket_disease` (57), `plum_pocket_disease` (18) |
| `rice_blast` | `rice_blast` (65), `rice_rice_blast` (83) |
| `rice_sheath_blight` | `rice_rice_sheath_blight` (72), `rice_sheath_blight` (170) |
| `tobacco_mosaic_virus` | `tobacco_mosaic_virus` (49), `tobacco_tobacco_mosaic_virus` (41) |
| `tomato_spider_mites_two_spotted_spider_mite` | `tomato_spider_mites_two-spotted_spider_mite` (500), `tomato_spider_mites_two_spotted_spider_mite` (1,676) |
| `wheat_septoria_blotch` | `wheat_wheat_septoria_blotch` (79), `wheat_wheat_septoria_blotch_blotch_()` (106) |
| `zucchini_yellow_mosaic_virus` | `zucchini_yellow_mosaic_virus` (83), `zucchini_zucchini_yellow_mosaic_virus` (95) |

## 2. Crop-Only Folders & `crop='unknown'` Labels

- **`crop='unknown'` rows:** **`12,197`** (`118` unique labels)
  - Sources: `plantwild` (`6,159`), `plantseg` (`6,038`). **100%** of unknown-crop rows come from these two sources.
  - Recoverability of crop name: **All `12,197` / `12,197` rows** contain the crop name as the leading token in `label` (e.g., `banana_banana_anthracnose`, `citrus_citrus_canker`, `wheat_wheat_stripe_rust`, `zucchini_zucchini_powdery_mildew`). — **`Verified`** (crop name recoverable via taxonomy mapping).
  - Disease suffix artifacts found inside `crop='unknown'` `disease` strings: `{'_baidu': 585, '_bing': 1911, '_google': 601, '()': 238, '_copy': 1}`.

### 18 Crop-Only Folders (Missing Healthy/Disease Indicator)

Total images across the 18 crop-only folders: **`4,838`**.

| Folder | Count | Sources | `metadata.csv` `disease` field | Sample Original Path |
|---|---:|---|---|---|
| `banana` | 243 | plantwild:243 | `banana` | `PlantWild_processed/banana/image-00001.jpg` |
| `basil` | 588 | plantwild:588 | `basil` | `PlantWild_processed/basil/image-00001.jpg` |
| `bean` | 257 | plantwild:257 | `bean` | `PlantWild_processed/bean/image-00001.jpg` |
| `broccoli` | 269 | plantwild:269 | `broccoli` | `PlantWild_processed/broccoli/image-00001.jpg` |
| `cabbage` | 457 | plantwild:457 | `cabbage` | `PlantWild_processed/cabbage/image-00001.jpg` |
| `cauliflower` | 192 | plantwild:192 | `cauliflower` | `PlantWild_processed/cauliflower/image-00001.jpg` |
| `celery` | 210 | plantwild:210 | `celery` | `PlantWild_processed/celery/image-00001.jpg` |
| `coffee` | 138 | plantwild:138 | `coffee` | `PlantWild_processed/coffee/image-00001.jpg` |
| `cucumber` | 345 | plantwild:345 | `cucumber` | `PlantWild_processed/cucumber/image-00001.jpg` |
| `eggplant` | 240 | plantwild:240 | `eggplant` | `PlantWild_processed/eggplant/image-00001.jpg` |
| `garlic` | 227 | plantwild:227 | `garlic` | `PlantWild_processed/garlic/image-00001.jpg` |
| `ginger` | 175 | plantwild:175 | `ginger` | `PlantWild_processed/ginger/image-00001.jpg` |
| `lettuce` | 242 | plantwild:242 | `lettuce` | `PlantWild_processed/lettuce/image-00001.jpg` |
| `maple` | 316 | plantwild:316 | `maple` | `PlantWild_processed/maple/image-00001.jpg` |
| `pepper_bell` | 295 | plantdoc:61, plantwild:234 | `bell` | `PlantDoc_processed/pepper_bell/image-00001.jpg` |
| `plum` | 323 | plantwild:323 | `plum` | `PlantWild_processed/plum/image-00001.jpg` |
| `rice` | 251 | plantwild:251 | `rice` | `PlantWild_processed/rice/image-00001.jpg` |
| `tobacco` | 70 | plantwild:70 | `tobacco` | `PlantWild_processed/tobacco/image-00001.jpg` |

- **Finding — `Unresolved` (healthy vs. diseased status NOT recoverable from metadata):**
  - All 17 PlantWild-only crop folders and `pepper_bell` (`plantdoc`: 61, `plantwild`: 234) carry only the crop name in both `label` and `disease`, and their original paths give no healthy/disease hint.
  - Do **NOT** assume these are healthy leaves without verifying against the original PlantWild/PlantDoc release definitions and visually inspecting image samples.

## 3. Class Imbalance Statistics

- **Total classes:** `215`
- **Total images:** `144,751`
- **Minimum class count:** `1` (`cabbage_cabbage_black_rot_bing_-_copy`)
- **Maximum class count:** `13,158` (`cassava_mosaic_disease`)
- **Median class count:** `112.0`
- **Mean class count:** `673.26` (std: `1301.77`)
- **Max : Min ratio:** **`13,158 : 1`**
- **Classes with `< 10` images:** **`5`**
- **Classes with `< 50` images:** **`53`**
- **Classes with `< 100` images:** **`100`**

- **Finding — `Verified` (severe long-tail imbalance; minority classes preserved).**

Classes with `< 10` images:
- `cabbage_cabbage_black_rot_bing_-_copy`: `1`
- `tomato_two_spotted_spider_mites`: `2`
- `carrot_cavity_spot`: `2`
- `coffee_coffee_black_rot`: `6`
- `peach_rust_bing`: `8`

![Class Distribution Chart](agri/class_distribution.png)

## 4. Duplicate Overlap Check (`new_plant_diseases` vs `plantvillage`)

- **`new_plant_diseases` images checked:** `69,953` (`missing`: `0`)
- **`plantvillage` images checked:** `20,624` (`missing`: `0`)
- **Shared exact byte sizes:** `10,565` (all candidates MD5-hashed)
- **Exact MD5 cross-source matches:** **`0`**
- **Within-`plantvillage` exact MD5 duplicates:** **`0`** (across `14,135` size-collision candidates)
- **Within-`new_plant_diseases` exact MD5 duplicates:** *Not computed* (`66,893` size-collision candidates skipped to keep audit runtime bounded).

- **Exact cross-source MD5 duplicates — `Verified` (`0` found).**
- **Near-duplicate / augmented cross-source leakage — `Potential issue` (NOT ruled out by MD5!):**
  - Exact MD5 hashing only detects byte-identical files. Because `new_plant_diseases` is commonly derived from PlantVillage via offline augmentation/resaving/recompression, **perceptual hash (pHash/dHash) or embedding similarity checks** and source-aware splitting are still strongly recommended before finalizing train/val/test splits.

## 5. Metadata & `tomatoleaf` Split Audit

- **Total `tomatoleaf` rows:** `984`
- **Path prefix breakdown:** `{'TomatoLeaf_processed/images': 717, 'TomatoLeaf_processed/annotated': 267}`
- **Split tokens in original `path`:** `{'no_split_token': 717, 'train': 261, 'test': 6}`
- **Split tokens in any other source:** `NONE` (`{}`)

| Label | `no_split_token` | `train` | `test` |
|---|---:|---:|---:|
| `tomato_bacterial_spot` | 0 | 2 | 0 |
| `tomato_black_spot` | 0 | 105 | 3 |
| `tomato_early_blight` | 0 | 8 | 0 |
| `tomato_healthy` | 717 | 30 | 0 |
| `tomato_late_blight` | 0 | 69 | 1 |
| `tomato_mold` | 0 | 44 | 2 |
| `tomato_target_spot` | 0 | 3 | 0 |

- **Finding — `Verified` (NOT reliable as a dataset split):**
  - Only `267 / 984` `tomatoleaf` rows (`0.18%` of Agri-Foundation-145k) carry `/train/` (`261`) or `/test/` (`6`) tokens.
  - `717 / 984` rows (`all tomato_healthy`) have no split token at all.
  - There is **no validation split**, and `/test/` has only `6` diseased images across 3 classes (`0` healthy).
  - **CRITICAL Roboflow leakage signal (`Potential issue`):** Original filenames use `.rf.<hash>` Roboflow augmentation suffixes (e.g., `IMG_0212_JPG.rf.*` appears in **both** `TomatoLeaf_processed/images/` and `TomatoLeaf_processed/annotated/train/images/`!). Group by original camera stem (`IMG_xxxx`) when splitting `tomatoleaf` to avoid leakage.

## 6. Complete Class Frequency Table (215 Classes, Descending)

| Rank | Class Folder | Image Count |
|---:|---|---:|
| 1 | `cassava_mosaic_disease` | 13,158 |
| 2 | `tomato_yellow_curl_virus` | 5,348 |
| 3 | `tomato_healthy` | 3,430 |
| 4 | `apple_healthy` | 3,034 |
| 5 | `apple_scab` | 2,897 |
| 6 | `soybean_healthy` | 2,827 |
| 7 | `tomato_early_blight` | 2,813 |
| 8 | `tomato_late_blight` | 2,765 |
| 9 | `potato_late_blight` | 2,750 |
| 10 | `potato_early_blight` | 2,748 |
| 11 | `tomato_mold` | 2,716 |
| 12 | `blueberry_healthy` | 2,662 |
| 13 | `apple_black_rot` | 2,654 |
| 14 | `grape_black_rot` | 2,641 |
| 15 | `cassava_healthy` | 2,577 |
| 16 | `strawberry_healthy` | 2,569 |
| 17 | `squash_powdery_mildew` | 2,561 |
| 18 | `potato_healthy` | 2,528 |
| 19 | `tomato_septoria_spot` | 2,528 |
| 20 | `raspberry_healthy` | 2,522 |
| 21 | `orange_haunglongbing_(citrus_greening)` | 2,513 |
| 22 | `tomato_bacterial_spot` | 2,498 |
| 23 | `tomato_mosaic_virus` | 2,473 |
| 24 | `peach_healthy` | 2,427 |
| 25 | `grape_esca_(black_measles)` | 2,400 |
| 26 | `cassava_green_mottle` | 2,386 |
| 27 | `corn_(maize)_northern_blight` | 2,385 |
| 28 | `corn_(maize)_common_rust` | 2,384 |
| 29 | `grape_healthy` | 2,384 |
| 30 | `corn_(maize)_healthy` | 2,324 |
| 31 | `peach_bacterial_spot` | 2,297 |
| 32 | `strawberry_scorch` | 2,292 |
| 33 | `tomato_target_spot` | 2,287 |
| 34 | `cherry_(including_sour)_healthy` | 2,282 |
| 35 | `apple_cedar_rust` | 2,200 |
| 36 | `cassava_brown_streak_disease` | 2,189 |
| 37 | `grape_blight_(isariopsis_spot)` | 2,152 |
| 38 | `cherry_(including_sour)_powdery_mildew` | 2,104 |
| 39 | `corn_(maize)_cercospora_spot_gray_spot` | 2,052 |
| 40 | `tomato_spider_mites_two_spotted_spider_mite` | 1,676 |
| 41 | `pepper_bell_healthy` | 1,478 |
| 42 | `pepper_,_bell_bacterial_spot` | 1,394 |
| 43 | `wheat_leafblight` | 1,336 |
| 44 | `wheat_blackpoint` | 1,303 |
| 45 | `wheat_healthyleaf` | 1,250 |
| 46 | `wheat_fusariumfootrot` | 1,248 |
| 47 | `wheat_wheatblast` | 1,171 |
| 48 | `cassava_bacterial_blight` | 1,087 |
| 49 | `pepper_,_bell_healthy` | 1,008 |
| 50 | `pepper_bell_bacterial_spot` | 997 |
| 51 | `basil` | 588 |
| 52 | `tomato_spider_mites_two-spotted_spider_mite` | 500 |
| 53 | `cabbage` | 457 |
| 54 | `squash_healthy` | 407 |
| 55 | `apple_rust` | 391 |
| 56 | `citrus_citrus_canker` | 388 |
| 57 | `grape_downy_mildew` | 388 |
| 58 | `cucumber` | 345 |
| 59 | `corn_rust` | 342 |
| 60 | `cherry_healthy` | 338 |
| 61 | `wheat_wheat_stripe_rust` | 328 |
| 62 | `plum` | 323 |
| 63 | `maple` | 316 |
| 64 | `pepper_bell` | 295 |
| 65 | `corn_smut` | 292 |
| 66 | `wheat_wheat_head_scab` | 279 |
| 67 | `broccoli` | 269 |
| 68 | `wheat_wheat_powdery_mildew` | 262 |
| 69 | `corn_gray_spot` | 260 |
| 70 | `bean` | 257 |
| 71 | `rice` | 251 |
| 72 | `banana` | 243 |
| 73 | `lettuce` | 242 |
| 74 | `eggplant` | 240 |
| 75 | `peach_curl` | 235 |
| 76 | `garlic` | 227 |
| 77 | `cherry_spot` | 225 |
| 78 | `soybean_frog_eye_spot` | 212 |
| 79 | `celery` | 210 |
| 80 | `corn_northern_blight` | 208 |
| 81 | `zucchini_zucchini_powdery_mildew` | 203 |
| 82 | `cauliflower` | 192 |
| 83 | `wheat_wheat_loose_smut` | 191 |
| 84 | `corn_blight` | 189 |
| 85 | `cucumber_cucumber_powdery_mildew` | 185 |
| 86 | `cucumber_cucumber_angular_spot` | 182 |
| 87 | `pepper_bell_spot` | 182 |
| 88 | `apple_mosaic_virus` | 178 |
| 89 | `ginger` | 175 |
| 90 | `peach_brown_rot` | 170 |
| 91 | `rice_sheath_blight` | 170 |
| 92 | `coffee_coffee_rust` | 159 |
| 93 | `corn_healthy` | 156 |
| 94 | `banana_panama_disease` | 149 |
| 95 | `banana_banana_bunchy_top` | 142 |
| 96 | `soybean_downy_mildew` | 141 |
| 97 | `citrus_canker` | 140 |
| 98 | `wheat_wheat_stem_rust` | 140 |
| 99 | `coffee` | 138 |
| 100 | `citrus_citrus_greening_disease` | 133 |
| 101 | `wheat_wheat_rust` | 128 |
| 102 | `cabbage_cabbage_black_rot` | 122 |
| 103 | `soybean_rust` | 117 |
| 104 | `soybean_mosaic` | 115 |
| 105 | `bean_bean_rust` | 114 |
| 106 | `maple_maple_tar_spot` | 113 |
| 107 | `blueberry_rust` | 112 |
| 108 | `coffee_coffee_berry_blotch` | 112 |
| 109 | `pepper_bell_bell_blossom_end_rot` | 109 |
| 110 | `cherry_powdery_mildew` | 108 |
| 111 | `cucumber_cucumber_bacterial_wilt` | 108 |
| 112 | `tomato_black_spot` | 108 |
| 113 | `garlic_garlic_rust` | 106 |
| 114 | `wheat_wheat_septoria_blotch_blotch_()` | 106 |
| 115 | `citrus_greening_disease` | 104 |
| 116 | `grape_spot` | 99 |
| 117 | `strawberry_anthracnose` | 98 |
| 118 | `zucchini_zucchini_yellow_mosaic_virus` | 95 |
| 119 | `garlic_garlic_blight` | 92 |
| 120 | `soybean_bacterial_blight` | 89 |
| 121 | `banana_banana_black_streak` | 85 |
| 122 | `cabbage_cabbage_downy_mildew` | 84 |
| 123 | `rice_rice_blast` | 83 |
| 124 | `zucchini_yellow_mosaic_virus` | 83 |
| 125 | `lettuce_lettuce_downy_mildew` | 82 |
| 126 | `wheat_wheat_septoria_blotch` | 79 |
| 127 | `plum_plum_brown_rot` | 76 |
| 128 | `peach_scab` | 75 |
| 129 | `tomato_yellow_virus` | 75 |
| 130 | `banana_banana_black_streak_banana_black_sigatoka_()` | 74 |
| 131 | `wheat_wheat_bacterial_streak_(black_chaff)` | 73 |
| 132 | `carrot_carrot_cavity_spot` | 72 |
| 133 | `rice_rice_sheath_blight` | 72 |
| 134 | `grape_vine_vine_roll_disease` | 71 |
| 135 | `pepper_bell_bell_bacterial_spot` | 70 |
| 136 | `tobacco` | 70 |
| 137 | `banana_banana_anthracnose` | 69 |
| 138 | `zucchini_zucchini_bacterial_wilt` | 69 |
| 139 | `cucumber_angular_spot` | 68 |
| 140 | `grape_vine_roll_disease` | 67 |
| 141 | `ginger_ginger_sheath_blight` | 66 |
| 142 | `rice_blast` | 65 |
| 143 | `bean_mosaic_virus` | 64 |
| 144 | `cabbage_alternaria_spot` | 64 |
| 145 | `banana_banana_panama_disease` | 63 |
| 146 | `basil_basil_downy_mildew` | 63 |
| 147 | `broccoli_broccoli_alternaria_spot` | 62 |
| 148 | `soybean_brown_spot` | 61 |
| 149 | `tobacco_tobacco_brown_spot` | 61 |
| 150 | `carrot_carrot_alternaria_blight` | 60 |
| 151 | `tobacco_tobacco_blue_mold` | 58 |
| 152 | `banana_banana_cigar_end_rot` | 57 |
| 153 | `bean_bean_mosaic_virus` | 57 |
| 154 | `eggplant_eggplant_cercospora_spot` | 57 |
| 155 | `plum_plum_pocket_disease` | 57 |
| 156 | `bean_bean_halo_blight` | 56 |
| 157 | `bean_halo_blight` | 56 |
| 158 | `cabbage_cabbage_alternaria_spot` | 56 |
| 159 | `ginger_spot` | 55 |
| 160 | `garlic_blight` | 53 |
| 161 | `lettuce_mosaic_virus` | 52 |
| 162 | `banana_banana_cordana_spot` | 51 |
| 163 | `tobacco_mosaic_virus` | 49 |
| 164 | `bean_rust` | 46 |
| 165 | `blueberry_mummy_berry` | 46 |
| 166 | `eggplant_eggplant_phomopsis_fruit_rot` | 46 |
| 167 | `garlic_rust` | 46 |
| 168 | `cauliflower_cauliflower_alternaria_spot` | 45 |
| 169 | `cucumber_powdery_mildew` | 44 |
| 170 | `zucchini_zucchini_downy_mildew` | 43 |
| 171 | `blueberry_scorch` | 42 |
| 172 | `tobacco_tobacco_mosaic_virus` | 41 |
| 173 | `blueberry_anthracnose` | 40 |
| 174 | `lettuce_lettuce_mosaic_virus` | 39 |
| 175 | `raspberry_gray_mold` | 38 |
| 176 | `cauliflower_alternaria_spot` | 37 |
| 177 | `blueberry_botrytis_blight` | 36 |
| 178 | `broccoli_downy_mildew` | 36 |
| 179 | `celery_celery_early_blight` | 36 |
| 180 | `raspberry_yellow_rust` | 36 |
| 181 | `cucumber_bacterial_wilt` | 35 |
| 182 | `plum_plum_rust` | 34 |
| 183 | `cauliflower_cauliflower_bacterial_soft_rot` | 33 |
| 184 | `eggplant_eggplant_phytophthora_blight` | 33 |
| 185 | `plum_plum_pox_virus` | 32 |
| 186 | `lettuce_downy_mildew` | 31 |
| 187 | `raspberry_fire_blight` | 31 |
| 188 | `broccoli_broccoli_downy_mildew` | 29 |
| 189 | `celery_celery_anthracnose` | 29 |
| 190 | `pepper_bell_bell_frogeye_spot` | 29 |
| 191 | `coffee_rust` | 28 |
| 192 | `pepper_bell_bell_powdery_mildew` | 27 |
| 193 | `wheat_wheat_bacterial_streak_(black_chaff)_black_chaff_()` | 26 |
| 194 | `ginger_ginger_spot` | 25 |
| 195 | `maple_tar_spot` | 25 |
| 196 | `basil_downy_mildew` | 23 |
| 197 | `eggplant_cercospora_spot` | 23 |
| 198 | `tobacco_tobacco_frogeye_spot` | 21 |
| 199 | `ginger_sheath_blight` | 19 |
| 200 | `plum_pocket_disease` | 18 |
| 201 | `raspberry_spot` | 18 |
| 202 | `carrot_carrot_cercospora_blight_bing` | 17 |
| 203 | `celery_early_blight` | 16 |
| 204 | `plum_plum_bacterial_spot` | 16 |
| 205 | `wheat_wheat_bacterial_streak_(black_chaff)black_chaff_()` | 16 |
| 206 | `wheat_wheat_septoria_blotchseptoria_()` | 16 |
| 207 | `celery_anthracnose` | 15 |
| 208 | `coffee_coffee_brown_eye_spot` | 14 |
| 209 | `peach_anthracnose` | 13 |
| 210 | `broccoli_broccoli_ring_spot` | 10 |
| 211 | `peach_rust_bing` | 8 |
| 212 | `coffee_coffee_black_rot` | 6 |
| 213 | `carrot_cavity_spot` | 2 |
| 214 | `tomato_two_spotted_spider_mites` | 2 |
| 215 | `cabbage_cabbage_black_rot_bing_-_copy` | 1 |
