# Phase 6 — Complete Image Preprocessing & Data Pipeline Validation Report

- **Date:** 2026-12-31
- **Project:** `c:\Users\nagad\Downloads\LeafCG_Project(2)\LeafCG_Project`
- **Dataset (read-only):** `E:\Datasets\agri_foundation_v1_curated`
- **Mode:** Strictly read-only (no existing code, dataset files, checkpoints, or Python packages modified; no model training performed; no pretrained weights downloaded)
- **Files inspected:** `leafcg/data.py`, `leafcg/dataset_config.py`, `leafcg/config.py`, `baseline.py`, `train_ckl.py`, `train_cda.py`, `tests/test_curated_integration.py`

---

## Executive Summary & Kaggle Readiness Verdict

> **READY FOR KAGGLE TRAINING (WITH RECOMMENDED PRE-RUN IMPROVEMENTS).**

The core data loading, EXIF/RGB handling, deterministic validation/test transforms, ImageNet normalization, label preservation, reversible non-contiguous `class_id` mapping, duplicate-group-aware library selection, `PKSampler`, and `MultiCrop` pipelines all **pass CPU read-only smoke tests with zero leakage and zero decode failures**.

No hard data-pipeline bugs block starting Kaggle experiments with `train_ckl.py` / `train_cda.py` / `baseline.py` (`ResNet50`, `EfficientNetV2-S`, `LeafCG ViT-B/16`). However, several **Medium/High quality & multi-backbone issues** (detailed in Section 4) should be reviewed before running full benchmark sweeps — notably `PKSampler` singleton oversampling (`~520–592×/epoch`), missing class weighting in `baseline.py`, missing `ConvNeXt-Tiny`/`ViT`/`DINOv2`/`DINOv3` configs in `baseline.py`, and `DINOv2` patch-14 non-divisibility at `256×256`.

---

## 1. Verification Results (13 Checks)

| # | Check | Status | Verified Evidence |
|---|---|---|---|
| 1 | **Image loading from actual curated dataset** | **PASS** | Loaded full manifests: `train=97,060`, `validation=20,834`, `test=20,818` (`138,712` total). `verify_labels=True` passed all rows with `0` errors. Edge-case decode check across all `RGBA`, `CMYK`, `MPO`, `tiny<64px`, `exif=3`, `exif=8` images: **`111/111 OK, 0 failed`**. |
| 2 | **RGB conversion & EXIF orientation correction** | **PASS** | `open_rgb()` returned `RGB` for `5/5` sampled items in every mode (`RGBA`, `CMYK`, `MPO`, `PNG`-with-`.jpg`-ext, `tiny<64px`, `exif_6`, `exif_8`, `exif_3`, `extreme_ar`). Applying `exif_transpose=True` changed pixels/size on **`5/5` `exif_6`, `5/5` `exif_8`, `5/5` `exif_3`**, and `0/5` non-rotated edge cases. |
| 3 | **Training augmentation functionality** | **PASS** | Two draws of the same 8-image `mode="train"` batch (`shuffle=False`) produced stochastic variations: `max_diff=4.4643`, `mean_abs_diff=0.7203`, `same_labels=True`, `finite=True`. |
| 4 | **Deterministic validation & test transforms** | **PASS** | Repeated `mode="eval"` passes: validation `exact_equal=True (max_diff=0.0)`, test `exact_equal=True (max_diff=0.0)`. |
| 5 | **Correct normalization** | **PASS** | Exact check against manual `(arr/255 - mean)/std` (`[0.485, 0.456, 0.406] / [0.229, 0.224, 0.225]`): **`max_err=0.000000e+00`**. Val range `[-2.118, 2.640]`, Test range `[-2.118, 2.640]` (matches exact theoretical bounds `[-2.118, 2.640]`). Val ch_mean `[0.206, 0.453, -0.085]`, ch_std `[0.987, 0.922, 1.097]`; Test ch_mean `[-0.032, 0.117, -0.028]`, ch_std `[0.956, 0.911, 1.069]`. All tensors finite. |
| 6 | **DataLoader output dimensions & labels** | **PASS** | `eval` batches: `val=(21, 3, 256, 256)`, `test=(21, 3, 256, 256)`, `float32`. Label round-trip (`lmap.decode(y) == class_name` and `decode_class_id(y) == int(class_id)`): **PASS** on train (`8/8`), validation (`21/21`), test (`21/21`). |
| 7 | **CNN & ViT input compatibility** | **PASS (with size caveats)** | Forward shape smoke tests (`weights=None`, `eval`, `no_grad`) verified — see Section 2 table. LeafCG `Encoder("vit_b_16")` works at `256×256` (`cls=(2,768), patches=(2,484,768), side=22`). |
| 8 | **Class weights & weighted sampling** | **NOT IMPLEMENTED** | Zero hits for `WeightedRandomSampler`, `class_weight`, `compute_class_weight`, or `weight=` anywhere in `.py` files. `baseline.py` uses unweighted `cross_entropy`. |
| 9 | **`PKSampler` handling of small & singleton classes** | **PASS (functional) / WARNING (imbalance)** | `PKSampler(batch=16, k=4)` on `97,060` rows: `p=4, k=4, batches=6,066`, yields `97,056` samples covering **`196/196`** classes. Singleton-only `[0, 1]` works (`len=8`). `triplet_loss` with identical singleton positives is finite (`0.3681`). **Caveats:** see Issues #1 and #6 below (each singleton repeats `520–592×/epoch`; `batch=3, k=4` returns `len=6`). |
| 10 | **`MultiCrop` functionality for CDA** | **PASS (with tiny-image caveat)** | Tested on normal, `tiny<64px`, and `extreme_ar` rows: `big=(6, 2, 3, 256, 256)`, `small=(6, 6, 3, 256, 256)`, all finite. Tiny-image (`36×39`) local crop stds `[0.447..1.058]` — no degenerate blank tensors, though `5%` area crop is only **`~8×8 px`** upscaled to `256×256` (Issue #5). |
| 11 | **ResNet50 / EfficientNetV2-S / ConvNeXt-Tiny / ViT / DINOv2 / DINOv3 compatibility** | **PARTIAL** | See Section 2 matrix. `256×256` works for CNNs, LeafCG ViT-B/16, and DINOv3 (`patch=16`), **fails** for standard TorchVision `ViT-B/16` (`224` required), is **non-exact** for `DINOv2` (`patch=14`), and is smaller than `EfficientNetV2-S` default (`384`). |
| 12 | **No data leakage between train / val / test (and library)** | **PASS** | `path` overlap: `tr&va=0, tr&te=0, va&te=0`. `duplicate_group_id` overlap: `tr&va=0, tr&te=0, va&te=0`. `pixel_sha1` overlap: `tr&va=0, tr&te=0, va&te=0`. `select_curated_library(0.05)`: `library=4,916`, `train_rest=92,146`, `num_classes=196`, `shared_with_library_classes=['cabbage_cabbage_black_rot_bing_-_copy', 'carrot_cavity_spot']`. `lib vs val/test pixel_sha1 overlap = 0 / 0`. Non-shared `lib vs rest`: `pixel_sha1 overlap = 0`, `dup_group overlap = 0`. |
| 13 | **No modification of original class names, class IDs, or split assignments** | **PASS** | Unique `class_name=196`, unique `class_id=196` (`0..214`, non-contiguous, exact bijection), exact split counts `97,060 / 20,834 / 20,818`. Train-only classes preserved: `broccoli_broccoli_ring_spot` (`lib=1, rest=4`), `cabbage_cabbage_black_rot_bing_-_copy` (`lib=1, rest=1` shared), `carrot_cavity_spot` (`lib=1, rest=1` shared). |

### Edge-Case Inventory Verified in Curated Dataset (`138,712` rows)
- `rgba`: `19` · `cmyk`: `6` · `mpo`: `9` · `png_fmt_jpg_ext`: `25`
- `tiny_lt64`: `32` (smallest `36×39`) · `extreme_ar (>= 2.5)`: `227`
- `exif_6`: `543` · `exif_8`: `24` · `exif_3`: `21` (total `588` non-1 EXIF orientations)
- `train_only`: `7` images (3 classes) · `manual_review`: `1,964` images

---

## 2. Verified Model Preprocessing Configurations

All TorchVision metadata inspected directly from `*.Weights` (no downloads); forward shape checks run with `weights=None` in `eval()` + `torch.no_grad()`.

| Model | Official Transforms (Resize / Crop) | Norm (Mean / Std) | Current `256×256` Pipeline | `224×224` Forward | In `baseline.py`? |
|---|---|---|---|---|---|
| **ResNet50** (`IMAGENET1K_V2`) | `232` / `224` (Bilinear) | ImageNet | `forward` **OK** `(2, 1000)` | **OK** `(2, 1000)` | Yes |
| **EfficientNetV2-S** (`IMAGENET1K_V1`) | **`384` / `384`** (Bilinear) | ImageNet | `forward` **OK** `(2, 1000)` *(sub-optimal resolution)* | **OK** `(2, 1000)` | Yes |
| **ConvNeXt-Tiny** (`IMAGENET1K_V1`) | `236` / `224` (Bilinear) | ImageNet | `forward` **OK** `(2, 1000)` | **OK** `(2, 1000)` | **No** |
| **ViT-B/16** (`IMAGENET1K_V1`, standard) | `256` / **`224`** (Bilinear) | ImageNet | **FAIL** (`AssertionError: Expected 224 but got 256`) | **OK** `(2, 1000)` | **No** |
| **LeafCG Encoder** (`vit_b_16`, `patch=16, stride=11`) | `256` (interpolated pos-emb `22×22`) | ImageNet | **OK** `cls=(2,768), patches=(2,484,768)` | **FAIL** (`362` vs `485` tokens) | N/A (`train_ckl.py` / `train_cda.py`) |
| **DINOv2** (`ViT-*/14`) | `224` (`16×16`) or `518` (`37×37`) | ImageNet | **NON-EXACT** (`256 / 14 = 18 rem 4`) | Compatible (`16×16`) | **No** |
| **DINOv3** (`ViT-*/16`, web LVD-1689M) | `224` (`14×14`) or `256` (`16×16`) | ImageNet* | **EXACT** (`256 / 16 = 16 rem 0`) | Compatible (`14×14`) | **No** |

*\*Note: DINOv3 satellite checkpoints (`SAT-493M`) use different normalization stats than ImageNet; web/LVD checkpoints use ImageNet stats.*

---

## 3. Code-Level Observations

- `leafcg/dataset_config.py`: clean path resolution (CLI → `LEAFCG_DATASET_ROOT` → `AGRI_DATASET_ROOT` → Kaggle default → Windows default), read-only, exact POSIX relative `image_path` resolution.
- `leafcg/data.py`: clean separation of transforms, `open_rgb()`, `LabelMapper`, `load_curated_split()`, `select_curated_library()`, and `build_dataloader()`. Zero writes to dataset.
- `train_ckl.py`: correctly preserves `label_map` + `library_info`, uses `PKSampler` + MLC + triplet loss, rejects `level`.
- `train_cda.py`: correctly filters `train` by `--unlabeled-sources` without re-splitting, uses `MultiCrop`, preserves LoRA/EMA/centering and checkpoint metadata, rejects `level`.
- `baseline.py`: uses curated `train` and `test`, reversible `LabelMapper`, rejects `level`; **does not** load `validation`, save checkpoints, or apply class weights/balanced sampling.

---

## 4. Issues Found & Proposed Fixes (Not Applied — Read-Only Audit)

| # | Severity | Issue | Proposed Fix |
|---|---|---|---|
| 1 | **High** | **`PKSampler` extreme singleton oversampling:** Uniform class sampling draws each 1-image class **`520–592` times/epoch** (vs `528` for the `9,210`-image majority class — seeing only `~5.7%` of `cassava_mosaic_disease` per epoch while memorizing singletons ~550×). | Add optional temperature-smoothed / square-root class sampling (`p(c) ∝ n_c^α`, e.g., `α=0.5`) or cap max repeats per class per epoch, and/or filter tiny artifact classes only in a documented experiment config (never mutating the curated CSVs). |
| 2 | **High** | **Local `evaluate.py` runtime blocked by `sklearn` ABI mismatch:** Base Anaconda has `numpy 2.2.6` + `scipy 1.13.1`, breaking `import sklearn.metrics` (scoring fails; `--help` works). | Fix in a dedicated venv/conda env (or run evaluation on Kaggle, where `numpy`/`scipy`/`sklearn` are matched). Do not touch base Anaconda without approval. |
| 3 | **Medium** | **No class weights / `WeightedRandomSampler` implemented:** `baseline.py` trains unweighted `cross_entropy` under severe imbalance (`1..9,210` train images). | Add optional `--class-weights` (`inverse` / `effective_num` / `sqrt`) or `--balanced-sampler` flag to `baseline.py` and `build_dataloader()`. |
| 4 | **Medium** | **Missing per-model preprocessing & backbones:** `baseline.py` lacks `convnext_tiny`, `vit_b_16`, `dinov2`, `dinov3`, and hardcodes `256×256` (`EfficientNetV2-S` expects `384×384`; standard `ViT-B/16` fails at `256×256`; `DINOv2` `patch=14` is non-exact at `256×256`). | Add a `MODEL_SPECS` map (`image_size`, `resize`, `crop`, `mean`, `std`, `patch_size`) in `config.py` / `baseline.py` and pass `image_size` into `build_dataloader()`. |
| 5 | **Medium** | **`baseline.py` skips `validation` split and does not save checkpoints:** Cannot perform best-val checkpoint selection or run `evaluate.py`/confusion-matrix analysis later. | Load `validation` in `baseline.py`, evaluate every epoch, save best-val `.pth` + `label_map` + test metrics JSON. |
| 6 | **Low** | **`MultiCrop` local crop scale on tiny images (`<64px`):** For `32` tiny images (min `36×39`), `scale=(0.05, 0.4)` yields `~8×8 px` patches upscaled to `256×256`. | Raise `min_scale` adaptively when `min(w, h) < 64` (e.g., `max(0.05, (32 / min_side) ** 2)` capped at `0.6`). |
| 7 | **Low** | **`PKSampler` batch size edge case:** `PKSampler(batch=3, k=4)` yields actual batch size `6` (`p=2, k=3`), exceeding requested `batch=3`. | Guard `p` / `k` so `p * k <= batch` when `batch < 2`, or document `batch >= 8` requirement explicitly. |
| 8 | **Low** | **Direct square `Resize((256, 256))` distorts aspect ratio:** Applies to `227` extreme-aspect-ratio (`>= 2.5`) images in `eval` and `train`. | Optional `aspect_preserving=True` mode using `Resize(resize_size) + CenterCrop(crop_size)` for CNN/standard ViT eval comparison. |
| 9 | **Low** | **`EXIF=8` manual spot-check pending (from Phase 5.1):** `24` wheat images with `EXIF=8` are rotated by `exif_transpose=True` — technically correct per EXIF spec, but Phase 5.1 flagged them for visual spot-check. | Visually inspect a few of the 24 `wheat` `EXIF=8` images before finalizing orientation policy. |
| 10 | **Low** | **Hardcoded `train_ckl.py` library is recomputed in memory on every `evaluate.py` / `Predictor` call:** deterministic (`seed=42`), so consistent, **provided** `--library-fraction` and `seed` match. | Optionally persist the selected library row indices (outside the dataset folder, e.g., `outputs/library_ref.json`) during `train_ckl.py` so `evaluate.py` guarantees identical reference sets. |

---

## 5. Unresolved Items Summary

1. `numpy 2.2.6` / `scipy 1.13.1` mismatch in local base Anaconda (`evaluate.py` runtime scoring).
2. Local machine is CPU-only (`torch 2.14.0+cpu`, no CUDA); full training must run on Kaggle GPU or another CUDA host.
3. `app.py` remains on the legacy 3-task UI (`plant`, `disease`, `level`) and `data/library.csv`.
4. Existing `outputs/*.pth` and `data/*.csv` are untouched legacy synthetic artifacts (ignored in curated mode).
5. `leafcg_compatibility_audit.md` is `0` bytes on disk (left untouched).
6. Visual spot-check of the `24` `wheat` `EXIF=8` images from Phase 5.1 remains pending.

---

## 6. Final Confirmation

- **Pipeline verified on actual curated dataset (`E:\Datasets\agri_foundation_v1_curated`)?** Yes.
- **Any existing files, dataset images, labels, IDs, splits, checkpoints, or Python packages modified?** No.
- **Model training started?** No.
- **Ready for Kaggle model training?** **Yes — with the recommended pre-run adjustments** (set `LEAFCG_DATASET_ROOT=/kaggle/input/<your-slug>` if different from `agri-foundation-v1-curated`, review `PKSampler` singleton oversampling before full CKL runs, and use per-model `image_size` if adding `EfficientNetV2-S@384`, `ConvNeXt-Tiny`, `ViT@224`, or `DINOv2@224/518`).
