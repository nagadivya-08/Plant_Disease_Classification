# Pre-Integration Project State Snapshot

- **Recorded at:** 2026-12-31
- **Project root:** `c:\Users\nagad\Downloads\LeafCG_Project(2)\LeafCG_Project`
- **Curated dataset root (read-only):** `E:\Datasets\agri_foundation_v1_curated`
- **Purpose:** Baseline record taken **before** integrating the curated Agri-Foundation-v1 dataset path system into `LeafCG_Project`.

## 1. Existing Project Files

- Root scripts: `add_to_library.py` (1,148 B), `app.py` (1,539 B), `baseline.py` (2,549 B), `conftest.py` (0 B), `evaluate.py` (2,868 B), `prepare_manifest.py` (4,236 B), `train_cda.py` (3,790 B), `train_ckl.py` (4,318 B)
- Docs/config: `README.md` (3,696 B), `requirements.txt` (92 B), `leafcg_compatibility_audit.md` (0 B on disk)
- Package `leafcg/`: `__init__.py` (0 B), `config.py` (811 B), `core.py` (2,213 B), `data.py` (2,849 B), `heat.py` (297 B), `leaf.py` (1,381 B), `lora.py` (1,385 B), `model.py` (2,573 B), `predictor.py` (2,601 B)
- Legacy synthetic CSVs in `data/`: `library.csv` (3 rows), `library_unseen.csv` (1 row), `manifest.csv` (68 rows) — all reference broken `C:\Users\Shyam\.gemini\antigravity\...\synth_pv\...` paths
- Existing checkpoints in `outputs/` (untouched `tiny` synthetic trial models, 1,438,753 params, `dim=192`, `side=22`, `alpha=0.5`):
  - `plant.pth` (5,774,005 B), `plant_cda.pth` (5,777,909 B)
  - `disease.pth` (5,777,205 B), `disease_cda.pth` (5,778,037 B)
  - `level.pth` (5,774,005 B), `level_cda.pth` (5,777,909 B)
  - `thresholds.json` (101 B), `eval_val.json` (416 B), `eval_test.json` (503 B), `eval_unseen.json` (428 B)
- Tests: `tests/test_core.py` (2,822 B; 9 tests passing in previous run)

## 2. Verified Curated Dataset State (Read-Only)

- Root: `E:\Datasets\agri_foundation_v1_curated`
- Split manifests (30 columns each; primary path column `image_path`):
  - `train/train.csv`: `97,060` rows, `196` classes
  - `validation/validation.csv`: `20,834` rows, `193` classes
  - `test/test.csv`: `20,818` rows, `193` classes
  - `manifests/all_images_curated.csv`: `138,712` rows
- Non-contiguous `class_id`: `0..214` with 19 quarantined IDs missing (`[6, 15, 18, 31, 36, 51, 55, 69, 85, 92, 97, 102, 115, 120, 141, 156, 173, 180, 190]`).
- Bijection check: `0` conflicts between `class_name` and `class_id`; `0` path/folder mismatches across all `138,712` rows.
- Train-only classes (0 rows in validation and test): `broccoli_broccoli_ring_spot` (5), `cabbage_cabbage_black_rot_bing_-_copy` (1), `carrot_cavity_spot` (1).
- Non-RGB images: `19` RGBA, `6` CMYK; non-trivial EXIF orientation: `588` (`377` train, `107` val, `104` test); tiny `<64px`: `32`.
- Severity / mask columns: none (severity grading excluded from current pipeline).
- Phase 5.1 verification (`reports/phase5_1_verification.json`): `all_passed: true` (144,751/144,751 SHA-256 pairs verified; 0 leakage).

## 3. Environment State (Unmodified)

- `C:\Users\nagad\anaconda3\python.exe` — Python `3.12.7`
- Working: `torch 2.14.0+cpu`, `torchvision 0.29.0+cpu`, `numpy 2.2.6`, `cv2 5.0.0`, `PIL 10.4.0`, `streamlit 1.37.1`, `pytest 7.4.4`
- Known issue (not modified): `scipy 1.13.1` / `sklearn` import fails under NumPy `2.2.6` ABI mismatch (`numpy.core.multiarray failed to import`).
- Hardware: CPU-only (CUDA unavailable; `nvidia-smi` not found).

## 4. Planned Changes (Approved)

- Create `leafcg/dataset_config.py` (Windows default + Kaggle default `/kaggle/input/agri-foundation-v1-curated` + env var override).
- Update `leafcg/config.py`, `leafcg/model.py` (optional metadata saving only), `leafcg/data.py`, `baseline.py`, `train_ckl.py`, `train_cda.py`, `evaluate.py`, `leafcg/predictor.py`.
- Default curated task: `class_name`; severity grading excluded from curated pipeline.
- Add `tests/test_curated_integration.py` and run `pytest`.
- Leave curated dataset, existing checkpoints, legacy synthetic CSVs, and Python environment untouched.
