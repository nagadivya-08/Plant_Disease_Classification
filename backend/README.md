# Backend — Plant Disease Detection and Severity Grading

This folder contains the initial directory structure for all AI/ML development, model training, evaluation, inference, and API code.

## Planned Technology Stack

- **Language:** Python
- **Deep Learning:** PyTorch
- **Computer Vision:** OpenCV
- **API Framework:** FastAPI

## Directory Structure

```text
backend/
├── config/
│   └── dataset_config.py      # Centralized dataset path configuration
├── datasets/
│   ├── classification/        # Classification task configs/metadata
│   ├── leaf_segmentation/     # Leaf segmentation task configs/metadata
│   ├── disease_segmentation/  # Disease segmentation task configs/metadata
│   └── manifests/             # Dataset split and path manifests (Phase 1)
├── preprocessing/             # Image and annotation preprocessing utilities
├── classification/            # Plant disease detection and classification
├── domain_adaptation/         # Domain adaptation experiments and modules
├── segmentation/              # Leaf and disease-region segmentation
├── severity/                  # Four-grade (0, 1, 2, 3) severity grading logic
├── explainability/            # Explainable AI (XAI) methods
├── open_set/                  # Open-set recognition/rejection modules
├── evaluation/                # In-domain and out-of-domain evaluation
├── checkpoints/               # Model weights saved during future training
├── results/                   # Logs, metrics, and generated visual outputs
├── notebooks/                 # Exploratory analysis and inspection notebooks
├── api/                       # FastAPI inference service
├── requirements.txt           # Placeholder dependency specification
└── README.md
```

## External Dataset Locations

Raw datasets remain unmodified at their original locations (paths will be configured in Phase 1):

- **Agri-Foundation-145k:** `E:\Datasets\agri_foundation_v1`
- **PlantSeg:** `E:\Datasets\plant_seg`

## Status

Folder structure only. No packages are installed, no dataset manifests exist, no model checkpoints are created, and no training or API code is implemented yet.
