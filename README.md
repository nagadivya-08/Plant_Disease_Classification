# Plant Disease Detection and Severity Grading

## Project Overview

This repository organizes the **Plant Disease Detection and Severity Grading** major project into two primary parts: a **Frontend** web interface and a **Backend** AI/ML and API system.

### Project Scope

1. Plant disease detection and classification.
2. Automatic disease severity grading using leaf and disease-region segmentation.
3. Domain adaptation and out-of-domain evaluation.
4. Explainable AI (XAI).

Severity grading uses four discrete grades: **0**, **1**, **2**, and **3**. Exact grading criteria and thresholds are not defined here and will be established during later development phases based on dataset inspection and methodology design.

*(Out of scope: treatment recommendations and crop yield prediction.)*

---

## Project Structure

```text
Major_Project/
├── frontend/
├── backend/
├── datasets/
│   ├── agri_foundation_v1/
│   └── plant_seg/
├── documentation/
└── README.md
```

### Purpose of the Frontend (`frontend/`)

The `frontend/` directory will hold the React.js web application providing the user interface for interacting with the backend API (uploading leaf images and inspecting detection, classification, segmentation, severity grade, and explainability outputs). No UI code is implemented yet.

### Purpose of the Backend (`backend/`)

The `backend/` directory will hold all Python-based AI/ML pipelines, dataset manifests, preprocessing, classification, domain adaptation, leaf and disease-region segmentation, severity grading, explainability (XAI), open-set evaluation, general evaluation, model checkpoints, experiment results, notebooks, and the FastAPI inference service. No models or training code are implemented yet.

### Workspace Dataset & Documentation Folders

- `datasets/agri_foundation_v1/` and `datasets/plant_seg/` are reserved workspace reference directories. Do not duplicate large raw dataset files into these folders.
- `documentation/` is reserved for project notes, reports, diagrams, and phase specifications.

---

## Technology Stack

- **Frontend:** React.js
- **Backend:** Python, PyTorch, OpenCV, FastAPI

---

## Dataset Locations

The original datasets are stored outside the workspace and must remain unmodified at their existing locations:

- **Agri-Foundation-145k:** `E:\Datasets\agri_foundation_v1`
- **PlantSeg:** `E:\Datasets\plant_seg`

Important notes:
- Do not move, copy, rename, delete, or modify the original datasets.
- Do not assume specific annotation formats or contents before inspecting the datasets.
- Dataset path configuration and manifest generation will be handled separately during Phase 1.

---

## Planned Development Phases

- **Phase 1 — Setup & Dataset Inspection:** Configure external dataset paths, inspect dataset structures and available annotations, and generate dataset manifests under `backend/datasets/manifests/`.
- **Phase 2 — Preprocessing & Baseline Classification:** Build preprocessing utilities and develop plant disease detection and classification models.
- **Phase 3 — Domain Adaptation & Open-Set / Out-of-Domain Evaluation:** Implement domain adaptation strategies and evaluate robustness on out-of-domain and open-set samples.
- **Phase 4 — Segmentation & Severity Grading:** Develop leaf and disease-region segmentation pipelines and implement the four-grade (`0`, `1`, `2`, `3`) severity grading module.
- **Phase 5 — Explainable AI (XAI) & Comprehensive Evaluation:** Integrate explainability methods and consolidate evaluation outputs in `backend/results/`.
- **Phase 6 — Backend API & Frontend Integration:** Expose trained inference pipelines via FastAPI (`backend/api/`) and build the React.js interface (`frontend/`) to consume the API.
- **Phase 7 — Final Testing & Documentation:** Complete end-to-end verification and finalize project reports inside `documentation/`.
