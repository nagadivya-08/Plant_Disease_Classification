# Phase 2 — Plant Disease Classification Pipeline (Agri-Foundation-145k)

Modular, reproducible PyTorch training, evaluation, and comparison pipeline designed for **Kaggle GPU Notebooks** using the frozen **Phase 1.5** group-aware manifests (`155` internal `effective_label`s).

> **Status:** Code generation only. No scripts or notebooks have been executed, no pretrained weights have been downloaded, and no training has been started.

---

## Directory Structure

```text
backend/phase2_classification/
├── configs/
│   └── training_config.yaml          # Centralized hyperparameters, paths, and per-model settings
├── data/
│   ├── preprocessing.py              # Architecture-specific resize/crop/norm + train-only aug
│   ├── dataset.py                    # AgriFoundationDataset (Kaggle/local resolver, RGB, corrupt handling)
│   └── dataloader.py                 # Seeded DataLoaders + optional WeightedRandomSampler
├── models/
│   ├── __init__.py                   # Unified `build_model()` factory
│   ├── resnet50.py                   # ResNet50 (torchvision IMAGENET1K_V2, 155-class head)
│   ├── efficientnetv2_s.py           # EfficientNetV2-S (torchvision IMAGENET1K_V1, 155-class head)
│   ├── convnext_tiny.py              # ConvNeXt-Tiny (torchvision IMAGENET1K_V1, 155-class head)
│   └── vit_s16.py                    # ViT-S/16 (timm `vit_small_patch16_224`, 155-class head)
├── training/
│   ├── losses.py                     # CrossEntropyLoss (`sqrt_inverse` / `inverse` / `effective_num` / `none`)
│   ├── optimizer.py                  # AdamW / SGD with per-model overrides
│   ├── scheduler.py                  # Cosine with warmup / cosine / plateau / step
│   └── trainer.py                    # Shared Trainer (AMP, grad clip, early stopping, resume, history)
├── evaluation/
│   ├── metrics.py                    # Accuracy, macro/weighted P/R/F1, per-class stats, latency
│   ├── confusion_matrix.py           # Raw/normalized .npy, .csv, and PNG heatmap
│   └── evaluate.py                   # Isolated stage evaluator (validation / internal_test / external_plantdoc)
├── comparison/
│   └── compare_models.py             # Cross-architecture tables, loss curves, size/latency/per-class plots
├── utils/
│   ├── reproducibility.py            # Seed 42, deterministic flags, worker_init_fn, env metadata
│   ├── checkpoint.py                 # Self-contained checkpoint save/load, params, size in MiB
│   └── logging.py                    # Console + file logging and Kaggle output tree creation
├── notebooks/
│   └── phase2_kaggle_training.ipynb  # Kaggle GPU notebook (unexecuted)
├── train.py                          # CLI training entry point
├── requirements.txt
└── README.md
```

---

## Frozen Dataset Rules

- **Source dataset:** Agri-Foundation-145k (`classification_train.csv`: `95,560`, `classification_validation.csv`: `20,559`, `classification_internal_test.csv`: `20,530`).
- **PlantDoc external evaluation:** `classification_external_eval_plantdoc.csv` (`2,499` rows) is strictly isolated for final domain-shift evaluation **after** model selection. Note: `corn_blight` and `tomato_yellow_virus` exist only in PlantDoc and are explicitly skipped and logged when scoring the `155`-class closed-set model.
- **PlantSeg:** Reserved for later segmentation/severity phases and **not** used in Phase 2.
- **Duplicate groups:** Train/val group isolation is asserted at DataLoader startup.

---

## Kaggle Dataset Attachment & Path Configuration

Attach three datasets in your Kaggle Notebook (`Add Input`):
1. **Agri-Foundation-145k images** → `/kaggle/input/<your-agri-dataset-slug>/data/...` (or contents of `data/` directly inside `<your-agri-dataset-slug>/`; `resolve_image_path()` handles both layouts).
2. **Frozen Phase 1.5 manifests** → `/kaggle/input/<your-manifests-dataset-slug>/` containing:
   - `classification_train.csv`
   - `classification_validation.csv`
   - `classification_internal_test.csv`
   - `classification_external_eval_plantdoc.csv`
3. **Code package** → `/kaggle/input/<your-code-dataset-slug>/backend/phase2_classification/...`

Update the three slug placeholders in `configs/training_config.yaml` (or pass `--data-root`, `--manifest-dir`, and `--output-dir` overrides in `phase2_kaggle_training.ipynb`).

All outputs are written to `/kaggle/working/plant_disease_phase2/`:
```text
plant_disease_phase2/
├── checkpoints/{resnet50,efficientnetv2_s,convnext_tiny,vit_s16}/
├── histories/
├── metrics/
├── confusion_matrices/
├── comparison/
├── configurations/
└── logs/
```

---

## Dependencies & Installation (Kaggle)

Kaggle GPU images already ship CUDA-enabled `torch` and `torchvision`. Install only missing packages:

```bash
pip install -q "timm>=0.9.16" "pyyaml>=6.0" "scikit-learn>=1.3.0"
```

---

## Execution Order (Do NOT Run Locally Unless Intended)

1. **Check GPU & attach datasets** in `notebooks/phase2_kaggle_training.ipynb`.
2. **Train each architecture independently** (saves `best_model.pt`, `last_model.pt`, history CSV/JSON, and shared `class_to_idx.json`):
   ```bash
   PYTHONPATH=/kaggle/input/<code-slug>/backend python -m phase2_classification.train \
     --config /kaggle/input/<code-slug>/backend/phase2_classification/configs/training_config.yaml \
     --models resnet50 efficientnetv2_s convnext_tiny vit_s16 \
     --data-root /kaggle/input/<agri-slug> \
     --manifest-dir /kaggle/input/<manifests-slug> \
     --output-dir /kaggle/working/plant_disease_phase2
   ```
   *(Add `--resume` to continue from `last_model.pt` across Kaggle session limits.)*
3. **Validation evaluation** (`--stage validation`) for model selection.
4. **Internal test evaluation** (`--stage internal_test`) **only after** model selection is locked.
5. **External PlantDoc evaluation** (`--stage external_plantdoc`) as the **final isolated stage** (known classes only; does not claim unseen-disease performance).
6. **Cross-model comparison:**
   ```bash
   PYTHONPATH=/kaggle/input/<code-slug>/backend python -m phase2_classification.comparison.compare_models \
     --output-dir /kaggle/working/plant_disease_phase2 \
     --stages validation internal_test external_plantdoc
   ```

---

## Class Imbalance Handling

`configs/training_config.yaml` defaults to `loss.class_weight_mode: "sqrt_inverse"` (`1 / sqrt(n)`, normalized to mean `1.0`, capped at `max_class_weight: 10.0`) with `label_smoothing: 0.05`. This preserves all `155` classes (including `extremely_low` classes with `n=1..5` train samples) while avoiding extreme gradient spikes from raw inverse frequency weighting (`13,158 : 1`).
