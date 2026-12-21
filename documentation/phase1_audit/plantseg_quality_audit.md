# Phase 1.2 — PlantSeg Quality Verification and Annotation Audit

- **Dataset Path (`backend/config/dataset_config.py` → `PLANTSEG_DATASET_PATH`):** `E:\Datasets\plant_seg`
- **Mode:** Read-only verification (no original images or masks modified, moved, copied, or renamed).
- **Finding Classifications:** Every finding is tagged as **`Verified`**, **`Potential issue`**, or **`Unresolved`**.

---

## Visual Artifacts Generated

- **Beet overlay directory (41 individual 4-panel overlays + 3 contact sheets):**
  - [contact_sheet_1.png](file:///c:/Users/nagad/OneDrive/Desktop/Major_Project/documentation/phase1_audit/plantseg/beet_overlays/contact_sheet_1.png) (items 1–14, lowest `dis_in_leaf %` first)
  - [contact_sheet_2.png](file:///c:/Users/nagad/OneDrive/Desktop/Major_Project/documentation/phase1_audit/plantseg/beet_overlays/contact_sheet_2.png) (items 15–28)
  - [contact_sheet_3.png](file:///c:/Users/nagad/OneDrive/Desktop/Major_Project/documentation/phase1_audit/plantseg/beet_overlays/contact_sheet_3.png) (items 29–41, all `100.0%` inside leaf)
- **EXIF alignment visual proof:** [exif_alignment_check.png](file:///c:/Users/nagad/OneDrive/Desktop/Major_Project/documentation/phase1_audit/plantseg/exif_alignment_check.png)
- **Rye empty mask inspection (`sick_117`):** [rye_sick_117.png](file:///c:/Users/nagad/OneDrive/Desktop/Major_Project/documentation/phase1_audit/plantseg/rye_sick_117.png)
- **Beet duplicate comparison (`sick_39` vs `sick_65`):** [beet_sick39_vs_sick65.png](file:///c:/Users/nagad/OneDrive/Desktop/Major_Project/documentation/phase1_audit/plantseg/beet_sick39_vs_sick65.png)
- **Mask threshold boundary zoom (`1, 64, 128, 192, 254`):** [mask_threshold_comparison.png](file:///c:/Users/nagad/OneDrive/Desktop/Major_Project/documentation/phase1_audit/plantseg/mask_threshold_comparison.png)

---

## 1. Beet Leaf & Disease Mask Alignment (`40` Unique Images / `41` Pairings)

### Quantitative Summary (threshold `>=128` for inspection only)
- **Matched images (by exact MD5, NOT filename):** `40` unique leaf images (`41` pairings because `beet/leaves/7` matches both `sick_39` and `sick_65`).
- **Unmatched beet leaves (`5`):** `1`, `12`, `25`, `39`, `45`.
- **Unmatched beet disease (`15`):** `sick_5`, `sick_6`, `sick_13`, `sick_19`, `sick_21`, `sick_27`, `sick_28`, `sick_38`, `sick_40`, `sick_53`, `sick_60`, `sick_63`, `sick_64`, `sick_68`, `sick_69`.
- **Aligned dimension match after `ImageOps.exif_transpose()`:** `41 / 41` (`100%`).
- **EXIF orientations in matched beet pairs:** `0` (`6`), `1` (`30`), `3` (`3`), `6` (`1`), `8` (`1`).
- **Disease pixels inside leaf mask (`dis_in_leaf %`):** min `7.00%`, median `92.55%`, mean `82.54%`, max `100.00%`
  - `== 100%`: `13` pairings (mostly close-up single-leaf shots).
  - `< 100%`: `28` pairings (`18` pairings `< 90%`).
- **Disease area / leaf area (`dis/leaf %`):** min `0.22%`, median `15.67%`, mean `43.38%`, max `767.50%`
  - Two pairings exceed `100%`: `leaf_37 <-> sick_29` (`767.50%`, `dis_in_leaf=12.06%`) and `leaf_14 <-> sick_15` (`112.53%`, `dis_in_leaf=75.38%`).

### Findings

1. **Pixel-level image/mask alignment — `Verified`**
   - Visual inspection of all 41 overlays across the three contact sheets confirms **no systematic spatial misalignment** between RGB images and either mask set after applying EXIF transpose to the RGB images.
   - Leaf contours cleanly trace leaf boundaries, and disease masks accurately fall on visibly necrotic, browned, yellowed, or spotted tissue.

2. **Disease pixels outside / exceeding leaf masks caused by multi-leaf vs. single-leaf annotation scope — `Verified` (data issue: `Potential issue` for severity grading)**
   - **Extreme case `leaf_37 <-> sick_29` (`dis/leaf=767.5%`, `dis_in_leaf=12.1%`):** Multi-leaf canopy image where `leaves_segmentation/37.png` masks **one small leaf** (`1.8%` of frame), while `disease_segmentation/sick_29.png` masks lesions across **multiple surrounding leaves** (`13.8%` of frame).
   - **Same pattern in `leaf_26 <-> sick_32` (`dis_in_leaf=7.0%`), `leaf_10 <-> sick_51` (`dis_in_leaf=17.9%`), `leaf_14 <-> sick_15` (`dis/leaf=112.5%`, `dis_in_leaf=75.4%`), and `leaf_13 <-> sick_43` (`dis_in_leaf=37.3%`).**
   - **Implication:** Computing raw `disease_px / leaf_px` directly from unpaired-scope ground-truth masks will produce **invalid / inflated severity ratios** (>100% possible!) unless the denominator leaf mask and numerator disease mask share the same leaf scope (e.g., intersecting disease mask with a single-leaf mask or annotating/segmenting all leaves in frame).

3. **EXIF orientation alignment — `Verified`**
   - In [exif_alignment_check.png](file:///c:/Users/nagad/OneDrive/Desktop/Major_Project/documentation/phase1_audit/plantseg/exif_alignment_check.png), all four tested EXIF-rotated examples (`beet/leaves/19` EXIF=8, `beet/disease/sick_7` EXIF=8, `rye/leaves/IMG_0809` EXIF=6, `rye/disease/sick_102` EXIF=8) align visually with precision after `ImageOps.exif_transpose()` on the RGB image only.
   - Matched `EXIF=3` (180° rotation) beet pairs (e.g., `leaf_28 <-> sick_22`, `leaf_7 <-> sick_39/65`) also align correctly in the contact sheets.
   - Across the entire PlantSeg dataset, **44 / 44** raw `(W, H)` mismatches match identically after EXIF transpose.

---

## 2. Rye Leaf vs. Disease Correspondence

### Quantitative Evidence
- **Exact filename stem matches:** `0` (`leaves`: `IMG_0809`..`IMG_0845`, `P1010142`..`P1010164`; `disease`: `sick_0`..`sick_182`).
- **Exact MD5 image matches:** `0`.
- **Perceptual `dHash` near-duplicate check (`64-bit`):** `0` pairs with Hamming distance `0`, `<= 5`, or `<= 10`. **Minimum Hamming distance across all `38 × 95 = 3,610` pairs is `17`.**
- **Camera models (EXIF):**
  - `leaves_segmentation` (`38` images): `Canon EOS 80D` (`22` images, `6000x4000` / `4000x6000`, 2017 timestamps) and `Olympus E-400` (`16` images, `3648x2736`, placeholder `0000:00:00 00:00:00`).
  - `disease_segmentation` (`95` images): `Olympus E-400` (`95` images: `62` at `3200x2400`/`2400x3200`, 2009 timestamps; `33` at `3648x2736`/`2736x3648`, placeholder `0000:00:00 00:00:00`).
- **Valid shared EXIF timestamps:** `0` (only placeholder `"0000:00:00 00:00:00"` appears in both).

### Findings
- **Disjoint image sets; no reliable pairings exist — `Verified`**
  - No artificial pairings were created. Rye leaf and disease subsets appear to originate from separate acquisition batches/cameras (and in the `E-400` `3648x2736` subset, perceptual hashing found no matching images).

---

## 3. Empty Disease Mask (`rye/disease_segmentation/masks/sick_117.png`)

- **Metadata:** Raw image `3200x2400`, EXIF orientation `6` (Olympus E-400, `2009:06:22 10:08:33`), transposed `2400x3200`, mask `2400x3200`, `min=0`, `max=0`, `nonzero=0`.
- **Visual inspection ([rye_sick_117.png](file:///c:/Users/nagad/OneDrive/Desktop/Major_Project/documentation/phase1_audit/plantseg/rye_sick_117.png)):**
  - The photo depicts a dense field stand of rye containing **clearly yellowed, orange/rust-spotted, and necrotic leaf blades**. It is **NOT** a healthy leaf scene.
- **Classification:**
  - Empty mask confirmed (`min=0, max=0, nonzero=0`) + visually symptomatic leaves — **`Verified`**.
  - Cause of empty annotation (accidentally missed mask vs. no target leaf designated by annotator) — **`Unresolved`**. Recommend excluding `sick_117` from disease-segmentation training/evaluation until manually re-annotated or confirmed.

---

## 4. Duplicate Beet Image (`sick_39` vs `sick_65`)

- **MD5 identity:** `be04559fb7b8416734e5bf558c3bd08c` — **byte-for-byte identical RGB photo**, also identical to `beet/leaves/7`.
- **EXIF:** Orientation `3` (180°), Samsung `SM-S901B`, `2023:08:09 09:56:25`.
- **Mask comparison at `>=128` ([beet_sick39_vs_sick65.png](file:///c:/Users/nagad/OneDrive/Desktop/Major_Project/documentation/phase1_audit/plantseg/beet_sick39_vs_sick65.png)):**
  - `sick_39`: `108,573` px (`110,383` at `>0`) — annotates ~10 lesion spots.
  - `sick_65`: `61,339` px (`62,355` at `>0`) — annotates only 5 of those spots (missing bottom-left, bottom-center, and bottom-right lesions).
  - Intersection: `40,933` px | `sick_39` only: `67,640` px | `sick_65` only: `20,406` px | **IoU: `0.3174`**.
  - Even shared spots show minor boundary offsets (visible blue/red halos around yellow centers).
- **Finding — `Verified` (duplicate image with inconsistent/incomplete re-annotations).**
  - **Risk:** Splitting `sick_39` and `sick_65` across train/val/test would cause **direct data leakage**, and keeping both injects conflicting labels. Group by image MD5 when splitting; resolve which annotation to keep (preferring `sick_39` or manual review) in the cleaning stage.

---

## 5. Mask Threshold Analysis (`1, 64, 128, 192, 254`)

Anti-aliased edge pixels (`1..254`) vary substantially in **relative impact** depending on whether the mask represents a large leaf or small/scattered lesions:

| Mask | Shape | `>= 1` px (`Δ vs 128`) | `>= 64` px (`Δ vs 128`) | `>= 128` px (ref) | `>= 192` px (`Δ vs 128`) | `>= 254` px (`Δ vs 128`) | `1..254` as `%` of `fg>=128` |
|---|---|---|---|---|---|---|---|
| `beet/leaves/1` | 2560×1920 | 833,789 (`+0.28%`) | 832,682 (`+0.14%`) | 831,488 | 830,369 (`-0.14%`) | 829,248 (`-0.27%`) | **0.55%** |
| `beet/leaves/10` | 1920×2560 | 1,372,700 (`+0.40%`) | 1,370,163 (`+0.21%`) | 1,367,247 | 1,363,885 (`-0.25%`) | 1,361,284 (`-0.44%`) | **0.84%** |
| `beet/disease/sick_70` | 1920×2560 | 552,461 (`+1.74%`) | 547,925 (`+0.91%`) | 543,002 | 538,345 (`-0.86%`) | 533,880 (`-1.68%`) | **3.44%** |
| `beet/disease/sick_15` | 4160×1920 | 5,000,257 (`+0.35%`) | 4,991,593 (`+0.18%`) | 4,982,858 | 4,973,839 (`-0.18%`) | 4,964,501 (`-0.37%`) | **0.75%** |
| `rye/leaves/IMG_0810` | 4000×6000 | 4,074,931 (`+0.23%`) | 4,070,733 (`+0.13%`) | 4,065,616 | 4,060,501 (`-0.13%`) | 4,055,679 (`-0.24%`) | **0.48%** |
| `rye/leaves/P1010164` | 2736×3648 | 87,718 (`+1.15%`) | 87,326 (`+0.70%`) | 86,721 | 86,222 (`-0.58%`) | 85,854 (`-1.00%`) | **2.16%** |
| `rye/disease/sick_132` | 3200×2400 | 351,613 (`+4.17%`) | 344,628 (`+2.10%`) | 337,527 | 330,529 (`-2.07%`) | 323,814 (`-4.06%`) | **8.27%** |
| `rye/disease/sick_98` | 2400×3200 | 101,584 (`+7.93%`) | 97,783 (`+3.89%`) | 94,121 | 90,461 (`-3.89%`) | 86,929 (`-7.64%`) | **15.64%** |

- **Finding — `Verified` (area sensitivity measured; final threshold not yet chosen).**
  - On large beet/rye leaf masks, anti-aliased edge pixels change area by `< ±0.5%`.
  - On small/fragmented disease spots (`rye/disease/sick_98`), boundary pixels span **`15.64%`** of foreground area (`±7.6%–7.9%` relative to `128`).
  - Zoomed boundary patches in [mask_threshold_comparison.png](file:///c:/Users/nagad/OneDrive/Desktop/Major_Project/documentation/phase1_audit/plantseg/mask_threshold_comparison.png) confirm smooth ~1–2 px anti-aliasing edges without salt-and-pepper noise in the interior. Note: no final threshold is selected in Phase 1.2.

---

## 6. Dataset Scope Ambiguity vs. Agri-Foundation-145k

- **Identity mismatch — `Unresolved` (confirm project intent):**
  - `E:\Datasets\plant_seg` contains only `beet` and `rye` (`234` photos, no disease-class names, no README).
  - Agri-Foundation-145k contains `10,983` images with `source='plantseg'` across `121` disease labels (zero `beet`/`rye` labels).
  - Confirm whether this `beet`/`rye` dataset is the intended segmentation source or whether a broader multi-crop PlantSeg release is also needed later.
