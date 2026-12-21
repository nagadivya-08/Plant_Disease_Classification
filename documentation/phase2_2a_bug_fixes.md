# Phase 2.2A — Approved Bug Fixes Report

Only the **four approved bugs** (`C-1`, `C-2`, `C-3`, `M-1`) from [phase2_2_code_audit.md](phase2_2_code_audit.md) were fixed. No original datasets, Phase 1.5 manifests, `155`-class mappings, split assignments, model architectures, or training hyperparameters were modified. DINOv2 and DINOv3 were **not** implemented; no weights were downloaded; no training or GPU operations were executed.

---

## 1. Files Changed (`8` Files)

| File | Bug(s) Fixed | Summary of Change |
|---|---|---|
| [utils/checkpoint.py](file:///c:/Users/nagad/OneDrive/Desktop/Major_Project/backend/phase2_classification/utils/checkpoint.py) | `C-1` | Added optional `extra_state` dict field to `save_checkpoint()` payload. |
| [training/trainer.py](file:///c:/Users/nagad/OneDrive/Desktop/Major_Project/backend/phase2_classification/training/trainer.py) | `C-1`, `M-1` | Added `_load_existing_history()`, `_is_better_raw()`, and `_restore_resume_state()` to persist and restore `best_score`, `best_epoch`, `epochs_without_improvement`, and truncated prior epoch history (`<= ckpt["epoch"]`), with backward-compatible reconstruction from `best_model.pt` and history if `extra_state` is absent. Added guard when `start_epoch > epochs` or patience is already exhausted. Wired `collect_corrupt_records()` to aggregate all worker PID logs into `{model}_{split}_corrupt.json`. |
| [notebooks/phase2_kaggle_training.ipynb](file:///c:/Users/nagad/OneDrive/Desktop/Major_Project/backend/phase2_classification/notebooks/phase2_kaggle_training.ipynb) | `C-2` | Added `RUN_INTERNAL_TEST = False` guard to Stage C and `RUN_EXTERNAL_PLANTDOC = False` guard to Stage D so **Run All** cannot accidentally run held-out test or external PlantDoc evaluation. |
| [requirements.txt](file:///c:/Users/nagad/OneDrive/Desktop/Major_Project/backend/phase2_classification/requirements.txt) | `C-3` | Updated `torch>=2.1.0` → `torch>=2.3.0` and paired `torchvision>=0.16.0` → `torchvision>=0.18.0` to match `torch.amp.GradScaler("cuda", ...)`. No other dependencies were upgraded. |
| [data/dataset.py](file:///c:/Users/nagad/OneDrive/Desktop/Major_Project/backend/phase2_classification/data/dataset.py) | `M-1` | Added optional `corrupt_log_path` and race-free per-worker PID JSONL writer (`_record_corrupt_worker_safe`), plus `clear_corrupt_worker_logs()` and `collect_corrupt_records()` helpers. |
| [data/dataloader.py](file:///c:/Users/nagad/OneDrive/Desktop/Major_Project/backend/phase2_classification/data/dataloader.py) | `M-1` | Wired `corrupt_log_path` into `build_train_val_loaders()` and `build_eval_loader()`, clearing stale `.pid*.jsonl` logs only when `clear_corrupt_logs=True` (fresh runs; preserved on `--resume`). |
| [train.py](file:///c:/Users/nagad/OneDrive/Desktop/Major_Project/backend/phase2_classification/train.py) | `M-1` | Passed per-model train/val worker corrupt log paths under `logs/` and set `clear_corrupt_logs=(not resume)`. |
| [evaluation/evaluate.py](file:///c:/Users/nagad/OneDrive/Desktop/Major_Project/backend/phase2_classification/evaluation/evaluate.py) | `M-1` | Passed stage corrupt log path into `build_eval_loader()`, aggregated worker PID logs via `collect_corrupt_records()`, wrote `{model}_{stage}_corrupt.json` when non-empty, and reported accurate `corrupt_files_count` and `corrupt_files_report`. |

---

## 2. Verification Results (Static Syntax & Import Checks Only)

Executed a read-only AST/JSON/YAML static check script (zero execution of `phase2_classification` modules, zero PyTorch/CUDA calls, zero weight downloads):

- **`PY_FILES_CHECKED`:** `26 / 26` `.py` files passed `ast.parse()`.
  - *Note:* The initial AST check caught an accidental duplicated edit block in `data/dataset.py` (substring collision between `return image, target` and `return image, target, meta`), which was immediately corrected and re-verified.
- **`REL_IMPORTS_AND_SYMBOLS_CHECKED`:** `27 / 27` relative imports and imported symbols resolved cleanly against on-disk AST definitions.
- **`YAML_VALID`:** `True` (`configs/training_config.yaml`, all `4` model entries intact).
- **`NB_VALID_JSON`:** `True` (`18` cells, `nbformat 4.5`). All code cells passed `ast.parse()` (shell `!` lines masked).
- **`NB_UNEXECUTED`:** `execution_count` non-null = `0`, non-empty `outputs` = `0`.
- **`NB_GUARDS`:** `RUN_INTERNAL_TEST = False` (`True`), `RUN_EXTERNAL_PLANTDOC = False` (`True`).
- **`REQ_ALIGNED`:** `torch>=2.3.0` (`True`), `torchvision>=0.18.0` (`True`).
- **`ERRORS`:** `0`.

*(Third-party runtime imports such as `torch`, `torchvision`, `timm`, `sklearn`, and `tqdm` were not executed or imported at runtime per strict instructions.)*

---

## 3. Issues Intentionally Left Unresolved (Out of Phase 2.2A Scope)

The following Phase 2.2 audit warnings/minor items remain intentionally unchanged pending separate approval:

- **`M-2`:** Hardcoded `ViT-S/16` normalization (`mean/std = [0.5, 0.5, 0.5]`) — not yet resolved dynamically via `timm.data.resolve_model_data_config(model)`.
- **`M-3`:** `evaluation/evaluate.py` and `evaluation/metrics.py` do not pass `dtype=amp_dtype` to `torch.amp.autocast(...)`.
- **`M-4`:** `best_model.pt` includes full optimizer/scheduler/scaler state (`~3×` weights size), inflating `checkpoint_size_mb`.
- **`M-5` / `M-6`:** Sequential `4`-model run timeout risk on Kaggle (`9–12 h`); repeated `verify_paths_on_startup` `stat()` calls across runs.
- **`m-1`–`m-12`:** Partial-window `grad_accum_steps` scaling, explicit `labels=list(range(155))` in `trainer.py`, unused imports (`f1_score` in `metrics.py`, `csv` in `compare_models.py`), `present_classes_macro_f1` PlantDoc bar chart, `class_to_idx.json` equality verification, `persistent_workers` on `val_loader`, quoted `PYTHONPATH` in notebook, `cosine_warmup` doc note, empty-list guard in `evaluate.py`, `RandomVerticalFlip` configurability, deterministic CUDA `warn_only=True` note, and Kaggle slug placeholders (`<your-*-slug>`).
- **DINOv2 / DINOv3:** Not implemented (requirements documented in [phase2_2_code_audit.md](phase2_2_code_audit.md#L139-L194)).

*Stopping here and waiting for your approval before making further edits or running on Kaggle.*
