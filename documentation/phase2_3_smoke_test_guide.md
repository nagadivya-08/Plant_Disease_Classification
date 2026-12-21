# Phase 2.3 — Kaggle GPU Smoke Test Guide

Use [phase2_3_kaggle_smoke_test.ipynb](file:///c:/Users/nagad/OneDrive/Desktop/Major_Project/backend/phase2_classification/notebooks/phase2_3_kaggle_smoke_test.ipynb) to validate the Phase 2 classification pipeline end-to-end on a Kaggle GPU **before** starting full training runs.

---

## 1. Purpose & Safety Rules

- Runs on a **tiny subset only** (`32` training images, `16` validation images; `batch_size = 16`).
- Uses `ResNet50` (`pretrained=True`, `155` output classes) for `1` initial epoch + `1` resumed epoch (`epochs = 2`).
- Writes all artifacts to an **isolated directory**: `/kaggle/working/plant_disease_phase2_smoke_test/`.
- Does **NOT** modify original datasets, frozen Phase 1.5 manifests, or `configs/training_config.yaml`.
- Does **NOT** execute `internal_test` or `external_plantdoc` evaluation.
- Does **NOT** blindly reinstall or downgrade Kaggle's preinstalled PyTorch.

---

## 2. Kaggle Setup Checklist

1. **Create a new Kaggle Notebook** and upload `backend/phase2_classification/notebooks/phase2_3_kaggle_smoke_test.ipynb`.
2. **Attach three Input Datasets:**
   - **Code dataset:** Contains `backend/phase2_classification/...` (`CODE_ROOT = /kaggle/input/<your-code-dataset-slug>/backend`).
   - **Agri-Foundation-145k images dataset:** Contains `data/<class>/<image>.jpg` (or contents of `data/` directly; `resolve_image_path()` supports both).
   - **Frozen Phase 1.5 manifests dataset:** Contains:
     - `classification_train.csv`
     - `classification_validation.csv`
     - `classification_internal_test.csv`
     - `classification_external_eval_plantdoc.csv`
3. **Notebook Settings:**
   - **Accelerator:** GPU (e.g., `T4` or `P100`).
   - **Internet:** **On** (required to download ImageNet `IMAGENET1K_V2` pretrained weights for `ResNet50` on first run).
4. **Update the `3` placeholders in Cell 2:**
   ```python
   CODE_ROOT = Path('/kaggle/input/<your-code-dataset-slug>/backend')
   DATA_ROOT = Path('/kaggle/input/<your-agri-dataset-slug>')
   MANIFEST_DIR = Path('/kaggle/input/<your-manifests-dataset-slug>')
   ```

---

## 3. What Each Notebook Cell Verifies

| Cell | Check Performed | Expected Pass Signal |
|---:|---|---|
| `1` | Python, PyTorch, torchvision, CUDA, GPU, `torch.amp.GradScaler`, and required packages (no PyTorch reinstall) | `CUDA avail: True`, `torch.amp.GradScaler available: True`, all packages `OK` |
| `2` | `CODE_ROOT`, `DATA_ROOT`, `MANIFEST_DIR`, and `training_config.yaml` exist | `[OK]` printed for all `4` paths |
| `3` | All `4` Phase 1.5 manifest CSVs exist + first `5` paths resolve cleanly per manifest *(no evaluation run)* | `[OK]` with `sample resolved=5/5` for all `4` manifests |
| `4` | Build shared `155`-class `class_to_idx.json`, assert zero train/val `duplicate_group_id` leakage, load `32`/`16` subset batches | `[OK] Sample batch: imgs=(16, 3, 224, 224)` |
| `5` | Init `ResNet50` (`pretrained=True`, `155` outputs), run forward pass, class-weighted loss, AMP backward pass, grad clip, optimizer step | `[OK] Single step passed \| logits=(16, 155) \| finite loss` |
| `6` | Run `1`-epoch `Trainer.fit()` (train + val + checkpointing + `extra_state` + worker corrupt-log collector) | `best_model.pt`, `last_model.pt`, `resnet50_history.json`, and `extra_state` verified |
| `7` | Resume from `last_model.pt` (`epochs=2`) to verify fix **`C-1`** | `epochs present: [1, 2]`, `best_score` & `best_epoch` preserved, validation ran cleanly |
| `8` | Print full list and sizes of isolated smoke-test artifacts | `ALL SMOKE TESTS PASSED.` |

---

## 4. Troubleshooting Quick Reference

- **`PyTorch <2.3 lacks torch.amp.GradScaler`:** Switch Kaggle Notebook Environment to the latest image (default Kaggle GPU images ship PyTorch `2.4+`–`2.6+`).
- **`CODE_ROOT not found`:** Remember `backend/` must be the parent folder inside your uploaded code dataset, or point `CODE_ROOT` to the folder that directly contains `phase2_classification/`.
- **`timm MISSING`:** Run `!pip install -q --no-deps "timm>=0.9.16"` (or `pip install -q "timm>=0.9.16"`) — verify it does not downgrade `torch`. Note `ResNet50` does not need `timm`, only `ViT-S/16` does.
- **Pretrained weight download fails:** Verify Kaggle **Internet** is toggled **On** in Settings.

---

## 5. After Smoke Test Passes

1. Record GPU model, VRAM, PyTorch/CUDA versions, and epoch-1/epoch-2 smoke metrics.
2. Delete or ignore `/kaggle/working/plant_disease_phase2_smoke_test/` (keep production runs cleanly in `/kaggle/working/plant_disease_phase2/`).
3. Proceed to **controlled `1`-model-per-session** training using `notebooks/phase2_kaggle_training.ipynb` (keeping `RUN_INTERNAL_TEST = False` and `RUN_EXTERNAL_PLANTDOC = False` until validation-based model selection is complete).
