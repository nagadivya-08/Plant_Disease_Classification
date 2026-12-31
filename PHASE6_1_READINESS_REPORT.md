# Phase 6.1 — Pre-Training Corrections & Kaggle Readiness Report

- **Date:** 2026-12-31
- **Project:** `c:\Users\nagad\Downloads\LeafCG_Project(2)\LeafCG_Project`
- **Dataset (untouched, read-only):** `E:\Datasets\agri_foundation_v1_curated`
- **Reference:** `PHASE6_PREPROCESSING_VALIDATION_REPORT.md`
- **Strict restrictions honored:** No dataset/label/class_id/split changes, no training, no weight downloads, no checkpoint edits, no local Python environment changes.

---

## Final Kaggle Training Readiness Verdict

> **READY FOR KAGGLE MODEL TRAINING.**

All necessary pre-training corrections for `PKSampler`, per-model preprocessing specs, baseline training/validation/checkpointing, imbalance handling, `MultiCrop` tiny-image safeguards, and reproducibility persistence are implemented and verified (`23/23` tests passing). Remaining items are documented limitations (external DINOv2/DINOv3 weight loader on Kaggle, local Anaconda ABI mismatch, and legacy `app.py`).

---

## 1. Updated & Created Code Files

| File | Type | Corrections Implemented |
|---|---|---|
| `leafcg/config.py` | Modified | Added `MODEL_SPECS` + `MODEL_ALIASES` + `get_model_spec()` for `resnet50`, `efficientnet_v2_s`, `convnext_tiny`, `mobilenet_v2`, `vit_b_16`, `leafcg_vit_b_16`, `dinov2`, `dinov3` with patch-size divisibility & exact-size validation; added `MIN_CROP_REF_PX=64`, `MIN_CROP_TARGET_PX=32`. |
| `leafcg/data.py` | Modified | Upgraded `PKSampler` (`sample_mode="sqrt"`, optional `max_repeats_per_image`, `seed`, `p * k <= batch` bound fix including `batch < 4`, unique-positive preference when `n_c >= k`). Upgraded `build_transforms()` & `build_dataloader()` for per-model specs (`aspect_preserving`, `resize_size`, `crop_size`, `mean`, `std`, `model_name`). Added `adaptive_crop_scales()` tiny-image safeguard in `multi_crop()`. Added `compute_class_weights()`, `build_weighted_sampler()`, `compute_accuracy_and_macro_recall()`, `file_sha256()`, `collect_manifest_refs()`, `save_library_manifest()`, `load_library_manifest()`, and `record_run_metadata()`. |
| `baseline.py` | Modified | Added `convnext_tiny` and TorchVision `vit_b_16` (plus spec validation and clear external-loader notice for `dinov2`/`dinov3`); per-model transforms; validation loop every epoch (`loss`, `accuracy`, pure-NumPy `macro_recall`); saves **both** `<model>_<task>_best.pth` and `<model>_<task>_last.pth` with full metadata (`model_spec`, `label_map`, `seed`, `manifest_refs`); writes `<model>_<task>_summary.json`; adds optional `--class-weights` and `--sampler weighted`. Uses the exact same curated `train`/`validation`/`test` manifests for all models. |
| `train_ckl.py` | Modified | Switched `PKSampler` default to `--pk-mode sqrt` (legacy `--pk-mode uniform` retained) + optional `--pk-max-repeats`; added `--seed`; persists CKL reference library to `<out>/<task>_library.json` and run metadata to `<out>/<task>_run_meta.json` (seed, `model_spec`, `pk_mode`, `library_info`, manifest SHA-256 refs). Preserves MLC, `class_logits`, and `triplet_loss`. |
| `train_cda.py` | Modified | Added `--seed`; enabled `safe_tiny=True` in `MultiCrop`; carries forward checkpoint metadata (`label_map`, `library_ref`, `model_spec`, `manifest_refs`) and writes `<out>/<task>_{cda|full}_run_meta.json`. Preserves Teacher–Student EMA, DINO centering, LoRA, `merge_lora`, and `full` mode. |
| `evaluate.py` | Modified | Added `--library-ref` to load the exact persisted CKL reference library JSON saved by `train_ckl.py`. |
| `leafcg/predictor.py` | Modified | Added `library_ref` support and auto-discovery of `<out>/<task>_library.json` in curated mode when `fraction == 1.0`. |
| `tests/test_phase6_1_corrections.py` | Created | 7 tests verifying every Phase 6.1 correction without training or downloading weights. |

---

## 2. Verification Numbers

### 2.1 `PKSampler` Before vs After (Curated Train: 97,060 rows, 196 classes, `batch=16, k=4`, 1 epoch)

| Metric | Legacy (`uniform`) | Fixed (`sqrt`, default) | Impact |
|---|---:|---:|---|
| Classes seen per epoch | `196 / 196` | `196 / 196` | All preserved |
| `cabbage_cabbage_black_rot_bing_-_copy` (`n=1`) | `576` draws | **`16` draws** | **36× fewer repeats** |
| `carrot_cavity_spot` (`n=1`) | `476` draws | **`28` draws** | **17× fewer repeats** |
| `broccoli_broccoli_ring_spot` (`n=5`) | `548` draws | **`80` draws** | **6.9× fewer repeats** |
| `cassava_mosaic_disease` (`n=9,210`) | `540` (`5.9%` unique) | **`2,824` (`30.7%` unique)** | **5.2× higher coverage** |
| Min / median / max draws per class | `396 / 492 / 648` | `16 / 256 / 2,824` | Balanced positive diversity |

### 2.2 Class Imbalance Analysis (Curated Train: 196 classes)
- `min=1`, `p10=17`, `median=69`, `mean=495.2`, `p90=1,734`, `max=9,210`
- `max/min = 9,210×`, `max/median = 132.5×`, `Gini = 0.7284`
- Classes `<5`: `3` · `<10`: `7` · `<20`: `25` · `<50`: `80` · `<100`: `116` · `>=1,000`: `42`
- **Class weights comparison** (mean-normalized, `max_ratio=20.0`):
  - `sqrt_inv`: `min=0.0893, median=1.0278, max=1.7853` *(recommended: smooth, avoids saturating median classes)*
  - `inverse`: `min=0.0605, median=1.2109, max=1.2109` *(saturates median class to cap)*
  - `effective_num`: `min=0.0625, median=1.2494, max=1.2494` *(saturates median class to cap)*
- Default in `baseline.py` stays `--class-weights none` for clean baseline comparisons, with `--class-weights sqrt_inv` / `--sampler weighted` ready for imbalance-mitigation runs.

### 2.3 Model Preprocessing Specs Verified (`get_model_spec` + `build_transforms("eval")`)
- `resnet50`: `resize=232, crop=224`, aspect-preserving, ImageNet norm
- `efficientnet_v2_s`: `resize=384, crop=384`, aspect-preserving, ImageNet norm
- `convnext_tiny`: `resize=236, crop=224`, aspect-preserving, ImageNet norm
- `vit_b_16` (TorchVision): exact `224×224` (`resize=256, crop=224`), `patch=16` (rejects `256`)
- `leafcg_vit_b_16`: exact `256×256`, `patch=16, stride=11` (rejects `224`)
- `dinov2`: `224×224` (or `518×518`), `patch=14` (rejects `256`)
- `dinov3`: `256×256` (or `224×224`), `patch=16` (ImageNet norm for web/LVD-1689M; note SAT checkpoints differ)

### 2.4 Evaluation Environment Compatibility (Read-Only Check)
- Local base Anaconda (`Python 3.12.7`): `numpy 2.2.6` + `scipy 1.13.1` → `sklearn` import **fails** (left untouched as instructed).
- Local `Python 3.13.5` (read-only check): **`numpy 2.5.1`, `scipy 1.18.0`, `sklearn 1.9.0`** → `accuracy_score` & `recall_score` **OK**.
- **Kaggle-safe pin recommendation:** use Kaggle's preinstalled matched stack (`numpy>=2.0, scipy>=1.14, scikit-learn>=1.5` OR `numpy<2, scipy>=1.11,<1.14, scikit-learn>=1.3,<1.6`).

### 2.5 Test Suite Results
- **`python -m pytest -v`:** **`23 passed in 98.76s`**
  - `tests/test_core.py`: `9/9 passed`
  - `tests/test_curated_integration.py`: `7/7 passed`
  - `tests/test_phase6_1_corrections.py`: `7/7 passed`
- **`py_compile`:** exited `0` for all updated/created modules.
- **Note:** During the first run of `test_phase6_1_corrections.py`, `PKSampler(batch=3, k=4)` returned `4 > 3`; fixed immediately so `p * k <= batch` always holds, and all `23/23` passed.

---

## 3. Remaining Known Limitations
1. **`dinov2` / `dinov3` backbone loading:** preprocessing specs are validated and ready, while actual backbone construction requires supplying the external `torch.hub` / `transformers` loader on Kaggle (no weights downloaded here).
2. **Local Anaconda `sklearn` mismatch:** `evaluate.py` scoring requires a matched NumPy/SciPy/scikit-learn environment (works on Kaggle or Python 3.13; `baseline.py` uses pure-NumPy metrics).
3. **Local CPU-only hardware:** full training should run on Kaggle GPU (`LEAFCG_DATASET_ROOT=/kaggle/input/<your-slug>` if different from `agri-foundation-v1-curated`).
4. **3 train-only classes & 2 singleton classes:** preserved untouched (`broccoli_broccoli_ring_spot`, `cabbage_cabbage_black_rot_bing_-_copy`, `carrot_cavity_spot`). Singletons have `0` validation/test rows and are safely shared between CKL `library` and `train_rest`.
5. **Visual spot-check of `24` `wheat` `EXIF=8` images:** still pending from Phase 5.1.
6. **`app.py` and legacy `outputs/*.pth` / `data/*.csv`:** untouched legacy demo artifacts (outside training scope; ignore during curated Kaggle runs).
7. **`leafcg_compatibility_audit.md`:** `0` bytes on disk (untouched).
