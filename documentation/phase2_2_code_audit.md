# Phase 2.2 — Static Code Audit Report (`backend/phase2_classification/`)

- **Audit Mode:** Strictly **read-only static code inspection** (zero Python execution, zero notebook execution, zero weight downloads, zero GPU operations, zero edits to any source file, manifest, or dataset).
- **Files Audited:** All **`30`** files under `backend/phase2_classification/`.
- **Classification Legend:** **`PASS`** | **`WARNING`** | **`FAIL`**

---

## Executive Readiness Verdict: **CONDITIONAL NO-GO (`FAIL` — Fix 3 Bugs Before Kaggle Execution)**

The overall architecture, modularity, manifest isolation, `155`-class head design, and Kaggle output layout are **solid and well-structured**. However, static tracing identified **`2` `FAIL` bugs** (broken `--resume` state tracking and accidental `Run All` leakage guard gap on Stage C/D), **`1` `FAIL` dependency mismatch** (`torch.amp.GradScaler` requires `torch>=2.3`, while `requirements.txt` states `>=2.1.0`), and several **`WARNING`** items (worker-lost `corrupt_files` reporting, hardcoded `ViT-S/16` normalization, missing `amp_dtype` in eval, optimizer-bloated checkpoint sizes, and Kaggle session-timeout risk).

**Do NOT launch full Kaggle GPU training until the Critical & Major fixes listed in Section 6 are approved and applied.**

---

## 1. Critical Issues (`FAIL`)

| ID | File & Lines | Issue | Impact |
|---|---|---|---|
| **C-1** | `training/trainer.py` (`L202–L216`, `L243–L271`) | **Broken `--resume` logic:** Resuming from `last_model.pt` sets `self.best_score = prev_metrics[self.monitor_metric]` and `self.best_epoch = ckpt["epoch"]` (the **last** epoch's metric, NOT the **best** epoch's metric!), resets `self.epochs_without_improvement = 0`, and initializes `self.history = []`, so `_save_history()` **overwrites and erases prior epochs** from `{model}_history.csv`/`.json`. | If a Kaggle session resumes after a non-best epoch, a **worse** model can overwrite `best_model.pt`, early-stopping patience restarts from 0, and epoch `1..N` history is lost. |
| **C-2** | `notebooks/phase2_kaggle_training.ipynb` (Stages C & D) | **Missing execution guard on `internal_test` and `external_plantdoc`:** Both stages are directly runnable code cells immediately following Stage B with markdown warnings only. Clicking **"Run All"** automatically executes held-out internal test **and** isolated PlantDoc evaluation with zero pause for human model selection. | Accidental violation of strict evaluation isolation. |
| **C-3** | `training/trainer.py` (`L72`), `requirements.txt` (`L5`) | **PyTorch API / version mismatch:** `trainer.py` uses `torch.amp.GradScaler("cuda", enabled=use_scaler)`, introduced in **PyTorch 2.3/2.4** (older versions use `torch.cuda.amp.GradScaler`). `requirements.txt` permits `torch>=2.1.0`. | Raises `AttributeError` if run on PyTorch `2.1.x`–`2.2.x`. |

---

## 2. Major Issues (`WARNING` / `FAIL`)

| ID | Status | File & Lines | Issue |
|---|---|---|---|
| **M-1** | **`FAIL`** | `data/dataset.py` (`L183`), `training/trainer.py` (`L295–L301`), `evaluation/evaluate.py` (`L139`) | **`corrupt_files` silently lost across `DataLoader` workers:** With `num_workers = 2`, each worker mutates its own forked/pickled copy of `self.corrupt_files`. The main process always reads `[]`, so `corrupt_files_count` is always reported as `0` and `*_corrupt.json` is never written even when corrupt images are skipped. |
| **M-2** | **`WARNING`** | `models/vit_s16.py` + `configs/training_config.yaml` (`L153–L156`) | **Hardcoded `ViT-S/16` normalization:** Config sets `mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]`, whereas several `timm` `vit_small_patch16_224` pretrained variants (`augreg` / `in21k_ft_in1k`) expect ImageNet stats `[0.485, 0.456, 0.406] / [0.229, 0.224, 0.225]`. Resolve dynamically via `timm.data.resolve_model_data_config(model)` or pin the exact `timm` weight tag. |
| **M-3** | **`WARNING`** | `evaluation/evaluate.py` (`L88`), `evaluation/metrics.py` (`L84`) | **`amp_dtype` ignored during evaluation & latency benchmarking:** `torch.amp.autocast(device_type=device.type, enabled=use_amp)` omits `dtype=`, forcing `float16` even if a model was trained with `bfloat16`. |
| **M-4** | **`WARNING`** | `training/trainer.py` (`L243–L263`), `utils/checkpoint.py` (`L29–L40`), `evaluation/evaluate.py` (`L103`) | **Optimizer state saved inside `best_model.pt`:** Both `best_model.pt` and `last_model.pt` include full `AdamW` optimizer/scheduler/scaler states (`~3×` weights size). All `4` models (`~2.2–2.8 GB` total) fit within Kaggle's `20 GB` `/kaggle/working/`, **but** reported `checkpoint_size_mb` reflects training checkpoint size rather than pure inference weights. |
| **M-5** | **`WARNING`** | `notebooks/phase2_kaggle_training.ipynb` (Stage A) | **Kaggle session-timeout risk:** Training all `4` models × `20` epochs × `95,560` images sequentially (`efficientnetv2_s` at `300×300`) will almost certainly exceed Kaggle's `9–12 h` session limit. Train **1 model per Kaggle session** and persist `/kaggle/working/plant_disease_phase2/` between runs. |
| **M-6** | **`WARNING`** | `data/dataset.py` (`L134–L160`) | **Repeated startup `stat()` overhead:** `verify_paths_on_startup: true` checks `116,119` paths per model (up to `2×` per path if `data/` prefix differs) = `464k–929k` filesystem calls across 4 models on `/kaggle/input/`. |

---

## 3. Minor Issues (`WARNING`)

| ID | File & Lines | Issue |
|---|---|---|
| **m-1** | `training/trainer.py` (`L111–L119`) | If `grad_accum_steps > 1`, the final partial accumulation window (when `len(loader) % grad_accum_steps != 0`) is divided by `grad_accum_steps` instead of actual window size. (No-op for default `grad_accum_steps: 1`.) |
| **m-2** | `training/trainer.py` (`L153–L156`) | `precision_score`/`recall_score`/`f1_score` omit `labels=list(range(self.num_classes))` (unlike `evaluation/metrics.py`). Safe today (all `155` classes exist in val), but fragile if a singleton validation sample (`tomato_black_spot`, `n=1`) were ever skipped as corrupt. |
| **m-3** | `evaluation/metrics.py` (`L11`), `comparison/compare_models.py` (`L6`) | Unused imports: `f1_score` in `metrics.py`, `csv` in `compare_models.py`. |
| **m-4** | `comparison/compare_models.py` (`L159`, `L169`) | Bar chart labels `macro_f1` as `"Macro F1 (155 classes)"` even on `external_plantdoc` (where `present_classes_macro_f1` across the `25` present classes is more meaningful). Size/latency plot drops duplicates using the first available stage without annotating device/AMP/stage. |
| **m-5** | `train.py` (`L54`), `data/dataset.py` (`L56–L66`) | `class_to_idx.json` is overwritten on each model run instead of asserting equality with an existing saved mapping (deterministic sort makes them identical today, but explicit verification is safer). |
| **m-6** | `data/dataloader.py` (`L119–L138`) | `val_loader` uses `persistent_workers=True` alongside `train_loader`, holding `4` worker processes simultaneously on Kaggle's 2–4 CPU container (extra RAM pressure). |
| **m-7** | `notebooks/phase2_kaggle_training.ipynb` (Cells 2, 6–9) | Cell 2 reinstalls `scikit-learn>=1.3.0` (risks unnecessary wheel churn on Kaggle); `!PYTHONPATH={CODE_ROOT}` is unquoted (safer as `PYTHONPATH="{CODE_ROOT}"`). |
| **m-8** | `training/scheduler.py` (`L29–L31`) | `cosine_warmup` starts epoch `0` at `(epoch + 1) / warmup_epochs` = `50%` of base LR (for `warmup_epochs=2`), not near zero. Valid, worth documenting clearly. |
| **m-9** | `evaluation/evaluate.py` (`L121`) | `per_class_rows[0]` lacks an empty-list guard (harmless while `num_classes=155`). |
| **m-10** | `data/preprocessing.py` (`L41`) | `RandomVerticalFlip(p=0.5)` is always enabled; ideal for detached top-down leaves (`plantvillage`), slightly unnatural for upright field photos (`cassava`/`wheat`/`plantdoc`). Consider making it configurable/reviewed in ablation. |
| **m-11** | `utils/reproducibility.py` (`L31`) | `torch.use_deterministic_algorithms(True, warn_only=True)` logs warnings rather than guaranteeing strict bitwise CUDA determinism. |
| **m-12** | `configs/training_config.yaml` (`L16`, `L19`, `L158`) | Kaggle dataset slug placeholders (`<your-*-slug>`) must be populated before execution; `timm` pretrained weights require Internet enabled (or offline weights dataset). |

---

## 4. Missing Implementations / Optional Enhancements

- **No persistent corrupt-image log collector** across multiprocessing workers (e.g., append-only JSONL/log or main-process integrity pre-check).
- **No inference-only weight export** (`best_model_weights.pt`, `state_dict` only, without optimizer state) for accurate deployment size reporting and later FastAPI backend integration.
- **No `present_classes_macro_f1` chart** in `compare_models.py` for external PlantDoc domain-shift evaluation.
- **No explicit top-k accuracy (e.g., Top-5)** — optional nice-to-have for a `155`-class plant disease benchmark.
- **No offline-weights path option** in `configs/training_config.yaml` for Kaggle notebooks running with Internet disabled.

---

## 5. File-by-File Static Audit Summary (`30 / 30` Files)

| File | Syntax / Imports | Status | Notes |
|---|---|---|---|
| `__init__.py` | OK | **PASS** | Clean package marker. |
| `configs/training_config.yaml` | OK (YAML) | **WARNING** | Update Kaggle slugs; verify `vit_s16` mean/std (**M-2**, **m-12**). |
| `data/__init__.py` | OK | **PASS** | Clean marker. |
| `data/preprocessing.py` | OK | **PASS** | Clean train-only aug & deterministic eval transforms; minor note **m-10**. |
| `data/dataset.py` | OK | **FAIL** | Worker-process `corrupt_files` lost (**M-1**); startup `stat()` overhead (**M-6**). RGB + EXIF + path resolution + PlantDoc skip logic are solid. |
| `data/dataloader.py` | OK | **WARNING** | Train/val group isolation check **PASS**; `persistent_workers` on `val_loader` (**m-6**). |
| `models/__init__.py` | OK | **PASS** | Clean factory supporting all 4 models. |
| `models/resnet50.py` | OK | **PASS** | `Dropout(0.2) + Linear(in_features, 155)` verified. |
| `models/efficientnetv2_s.py` | OK | **PASS** | `Dropout(0.3) + Linear(in_features, 155)` verified. |
| `models/convnext_tiny.py` | OK | **PASS** | Preserves `LayerNorm2d + Flatten`, outputs `155` classes. |
| `models/vit_s16.py` | OK | **WARNING** | `timm` `vit_small_patch16_224` with `num_classes=155` verified; pin weight tag / resolve data config (**M-2**). |
| `training/__init__.py` | OK | **PASS** | Clean marker. |
| `training/losses.py` | OK | **PASS** | Clean `sqrt_inverse`/`inverse`/`effective_num`/`none` + cap + label smoothing; handles `n=0` safely. |
| `training/optimizer.py` | OK | **PASS** | Clean `AdamW`/`SGD` with per-model LR/WD overrides. |
| `training/scheduler.py` | OK | **PASS** | Clean epoch-level schedulers; warmup note (**m-8**). |
| `training/trainer.py` | OK | **FAIL** | Broken `--resume` (**C-1**); `torch.amp.GradScaler` version mismatch (**C-3**); worker `corrupt_files` (**M-1**); ckpt bloat (**M-4**); grad accum tail (**m-1**); val `labels=` (**m-2**). |
| `evaluation/__init__.py` | OK | **PASS** | Clean marker. |
| `evaluation/metrics.py` | OK | **WARNING** | Accurate overall/present/per-class metrics & CUDA sync latency; missing `amp_dtype` (**M-3**), unused `f1_score` (**m-3**). |
| `evaluation/confusion_matrix.py` | OK | **PASS** | Accurate raw/row-normalized `.npy`/`.csv`/PNG with readable 155-class handling. |
| `evaluation/evaluate.py` | OK | **WARNING** | Stage isolation & PlantDoc skip logic **PASS**; loads `best_model.pt` correctly; missing `amp_dtype` (**M-3**), `corrupt_files` (**M-1**), minor **m-9**. |
| `comparison/__init__.py` | OK | **PASS** | Clean marker. |
| `comparison/compare_models.py` | OK | **WARNING** | Unused `csv` (**m-3**); plot labels & stage annotation (**m-4**). |
| `utils/__init__.py` | OK | **PASS** | Clean marker. |
| `utils/reproducibility.py` | OK | **PASS** | Strong seeding + worker init + env capture; minor note **m-11**. |
| `utils/checkpoint.py` | OK | **PASS** | Clean save/load with metadata; note optimizer bloat (**M-4**). |
| `utils/logging.py` | OK | **PASS** | Exact Kaggle output tree created + dual stdout/file logging. |
| `train.py` | OK | **WARNING** | Clean CLI entry point; verify existing `class_to_idx.json` instead of overwriting (**m-5**). |
| `notebooks/phase2_kaggle_training.ipynb` | OK (JSON `nbformat 4.5`, unexecuted) | **FAIL** | Missing `Run All` guard on Stage C/D (**C-2**); timeout risk (**M-5**); quote `PYTHONPATH` & drop `scikit-learn` pip pin (**m-7**). |
| `requirements.txt` | OK | **FAIL** | `torch>=2.1.0` incompatible with `torch.amp.GradScaler("cuda", ...)` — update to `torch>=2.3.0` (**C-3**). |
| `README.md` | OK | **PASS** | Clear structure, Kaggle setup, rules, and execution order. |

---

## 6. Key Requirement Verification Matrix

| Audit Check | Result | Notes |
|---|---|---|
| Python syntax (static, no execution) | **PASS** | Balanced syntax, valid imports, clean type annotations across all 30 files. |
| All 4 models output `155` classes | **PASS** | Verified directly in all 4 model builders. |
| Consistent `class_to_idx` across all stages | **PASS** | Built once alphabetically from `classification_train.csv`, reloaded by `evaluate.py`. *(Enhancement: assert equality on overwrite — **m-5**.)* |
| Training-time validation used for early stopping | **PASS** | Uses `val_macro_f1` (default) on `val_loader` only. |
| Stage B does not repeat training | **PASS** | Invokes `evaluation.evaluate --stage validation` only. |
| Stage C & Stage D load `best_model.pt` | **PASS** | Default checkpoint path is `checkpoints/{model}/best_model.pt`. |
| PlantDoc never in train/val/model selection | **PASS** | Never read by `train.py` or `build_train_val_loaders()`. |
| PlantDoc handles `corn_blight` & `tomato_yellow_virus` | **PASS** | `skip_and_report` skips & logs both explicitly and records `present_classes_macro_f1`. |
| Internal test isolated until after model selection | **WARNING** | Enforced by CLI design, **but** missing notebook boolean guard against `Run All` (**C-2**). |
| Missing/corrupt reporting transparent | **FAIL** | Missing check works, but `corrupt_files` dropped across worker subprocesses (**M-1**). |
| All outputs saved to `/kaggle/working/plant_disease_phase2/` | **PASS** | Exact 7-folder structure created by `ensure_output_structure()`. |
| Kaggle compatibility | **WARNING** | Good path flexibility, but watch session timeout (**M-5**), `torch>=2.3` (**C-3**), `timm` weights/Internet (**M-2**). |

---

## 7. Recommended Corrections (Awaiting Approval Before Editing)

1. **Fix `--resume` (`C-1`):** Persist `best_score`, `best_epoch`, and `epochs_without_improvement` inside `last_model.pt` and load existing `{model}_history.csv`/`.json` on resume instead of resetting to `[]`.
2. **Add Stage C / D guards in notebook (`C-2`):** Add `RUN_INTERNAL_TEST = False` and `RUN_EXTERNAL_PLANTDOC = False` booleans, plus quote `PYTHONPATH="{CODE_ROOT}"` and keep pip install minimal (`timm`, `pyyaml`).
3. **Align `torch.amp` API & `requirements.txt` (`C-3`):** Raise `torch>=2.3.0` (or add a safe `torch.cuda.amp.GradScaler` fallback for `2.1–2.2`).
4. **Fix worker corrupt-image logging (`M-1`):** Write corrupt image paths to an append-only log file (with lock/unique worker PID filename) under `logs/` and aggregate them in main process after each epoch/evaluation.
5. **Resolve `ViT-S/16` normalization dynamically (`M-2`):** Call `timm.data.resolve_model_data_config(model)` inside `train.py`/`evaluate.py` (or pin the exact `timm` weight tag and matching mean/std in YAML).
6. **Pass `dtype=amp_dtype` in `evaluate.py` and `metrics.py` (`M-3`).**
7. **Save lightweight inference weights (`best_model_weights.pt`) alongside training checkpoint (`M-4`)** and report inference checkpoint size cleanly.
8. **Disable `persistent_workers` on `val_loader` (`m-6`), add `labels=list(range(self.num_classes))` in `trainer.py` (`m-2`), remove unused imports (`m-3`), add `present_classes_macro_f1` chart for PlantDoc (`m-4`), verify existing `class_to_idx.json` equality (`m-5`), and fix partial-window `grad_accum_steps` scaling (`m-1`).**
9. **Add a note/mode to run 1 model per Kaggle session (`M-5`)** and skip redundant startup `stat()` checks after first verification (`M-6`).

---

## 8. Requirements to Extend the Pipeline with DINOv2 and DINOv3 *(Design Only — NOT Implemented)*

Both **DINOv2** and **DINOv3** are self-supervised vision foundation backbones that are strong candidates for Phase 2 classification (especially for **domain adaptation / out-of-domain PlantDoc generalization** and **open-set feature quality** in later phases).

### A. DINOv2 Requirements

- **Recommended Checkpoints (`timm`, public/ungated, Apache-2.0):**
  - `vit_small_patch14_reg4_dinov2.lvd142m` — `~22.1M` params, embed dim `384`, patch `14`, native `518×518` *(closest compute peer to `vit_s16` & `convnext_tiny`)*.
  - `vit_base_patch14_reg4_dinov2.lvd142m` — `~86.6M` params, embed dim `768`, patch `14`, native `518×518` *(higher accuracy, heavier VRAM)*.
  - *(Note: `reg4` variants include 4 register tokens to suppress high-norm attention artifacts, yielding cleaner features for downstream XAI and segmentation.)*
- **Dependencies:** Compatible with existing `timm>=0.9.16` and `torch>=2.3.0`.
- **Architecture & Head Adaptation:**
  - Load with `timm.create_model(name, pretrained=True, num_classes=155, img_size=image_size)` (or `num_classes=0` + custom `LayerNorm`/dropout/linear head for optional linear-probe vs. full fine-tuning).
  - Resolve normalization dynamically using `timm.data.resolve_model_data_config(model)` (avoid hardcoding mean/std!).
- **Resource & Kaggle Compatibility (T4 16 GB / P100 16 GB):**
  - At native **`518×518`** with patch `14`, sequence length is `(518/14)² = 1,369` tokens (+5 CLS/reg tokens), so **attention memory is much higher** than `224×224` (`196` tokens)!
  - On Kaggle T4/P100: use **`img_size=224` or `336`** (must be divisible by `14`, e.g., `224`, `308`, `336`, `518`), `batch_size=16–32` (for `vit_s14`) or `8–16` (for `vit_b14`) with `grad_accum_steps`, AMP `float16`, and **1 model per Kaggle session**.
  - Checkpoint size (with AdamW state): `~260 MB` (`ViT-S/14`) / `~1.0 GB` (`ViT-B/14`).

### B. DINOv3 Requirements (Meta FAIR, LVD-1689M)

- **Key Architectural Differences vs. DINOv2:**
  - **Rotary Position Embeddings (RoPE)** for flexible multi-resolution support.
  - **Gated MLP blocks** (e.g., SwiGLU-style FFN on specific/large variants) and **register tokens**.
  - Multi-student distillation from `ViT-7B`.
- **Recommended Checkpoints (Hugging Face / `timm`):**
  - **ViT family (patch `16`):** `ViT-S/16` (`~21M`), `ViT-S+/16` (`~29M`), `ViT-B/16` (`~86M`, e.g., `facebook/dinov3-vitb16-pretrain-lvd1689m`), `ViT-L/16` (`~300M` — heavy for single T4), `ViT-H+/16` (`~840M`), `ViT-7B/16` (`~6.7B` — impractical on Kaggle T4).
  - **ConvNeXt family:** `ConvNeXt-Tiny` (`~29M`), `ConvNeXt-Small` (`~50M`), `ConvNeXt-Base` (`~89M`), `ConvNeXt-Large` (`~198M`).
  - *Best Kaggle GPU fits:* **`ViT-S/16` (`~21M`)**, **`ViT-B/16` (`~86M`)**, or **`ConvNeXt-Tiny` (`~29M`)**.
- **Dependencies (UPGRADE REQUIRED):**
  - **`timm>=1.0.20`** *(current `requirements.txt` allows `timm>=0.9.16`, which does NOT include DINOv3!)* **OR** **`transformers>=4.56.0`** (+ `huggingface_hub` if loading via `AutoModel`/`AutoImageProcessor`).
  - `torch>=2.3.0` recommended.
- **License & Gated Access Requirement (`CRITICAL`):**
  - Released under a **custom DINOv3 License** (not Apache-2.0/MIT) with **gated access on Hugging Face**.
  - Before Kaggle execution, you **must** accept the license terms on the official Hugging Face model card **and** provide an `HF_TOKEN` via **Kaggle Secrets** (`kaggle_secrets.UserSecretsClient`) — OR pre-download weights locally after approval and attach them as a **private Kaggle Input Dataset** for offline loading.
- **Architecture & Head Adaptation:**
  - In `timm` (`>=1.0.20`): `timm.create_model("vit_base_patch16_dinov3", pretrained=True, num_classes=155)` (confirm exact registered tag in `timm>=1.0.20` when installing; handle `qkvb`/RoPE cleanly via `timm`).
  - In `transformers` (`>=4.56.0`): wrap `AutoModel.from_pretrained(checkpoint)` + pooler/`last_hidden_state[:, 0]` CLS token + custom `nn.Dropout` + `nn.Linear(hidden_size, 155)` head.
  - Supports **two training modes** worth adding to `training_config.yaml`: (1) **linear probe / frozen backbone** (fast, low VRAM, strong baseline) and (2) **full or layer-wise LR fine-tuning** (lower backbone LR, e.g., `1e-5`–`5e-5`, higher head LR `3e-4`–`1e-3`).
- **Resource & Kaggle Compatibility (T4 16 GB / P100 16 GB):**
  - Patch size `/16` at `224×224` produces only `196` patch tokens (much lighter than DINOv2's `518×518` patch `/14`!).
  - `ViT-S/16` / `ConvNeXt-Tiny`: `batch_size=32`, AMP `float16`, `~250–350 MB` full checkpoint (`~85–115 MB` weights-only).
  - `ViT-B/16`: `batch_size=16–32`, AMP `float16`, `~1.0 GB` full checkpoint (`~330 MB` weights-only).
  - Always run **1 model per Kaggle session** and keep `HF_TOKEN` out of code/configs/git!

### C. Required Pipeline Changes to Add DINOv2 / DINOv3 Cleanly (When Approved)

1. Add `models/dinov2.py` and `models/dinov3.py` and register them in `models/__init__.py` (`SUPPORTED_MODELS`) and `utils/logging.py` (`MODEL_SUBDIRS`).
2. Add optional `freeze_backbone` / `backbone_lr` / `head_lr` fields in `configs/training_config.yaml` and `training/optimizer.py` (for linear-probing and differential LR fine-tuning on foundation models).
3. Resolve transforms dynamically via `timm.data.resolve_model_data_config(model)` (or `AutoImageProcessor`) inside `train.py` / `evaluate.py`.
4. Upgrade `requirements.txt` to `torch>=2.3.0` and `timm>=1.0.20` (plus `transformers>=4.56.0` and `huggingface_hub` if using HF loading for DINOv3).
5. Add optional `HF_TOKEN` Kaggle Secret login cell in `phase2_kaggle_training.ipynb` (only for gated DINOv3 checkpoints) without storing secrets in files.

*No files were modified during this audit, and neither DINOv2 nor DINOv3 has been implemented yet. Stopping here and waiting for your approval before making corrections or extensions.*
