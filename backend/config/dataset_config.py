from pathlib import Path

# Original dataset locations
AGRI_DATASET_PATH = Path(
    r"E:\Datasets\agri_foundation_v1"
)

PLANTSEG_DATASET_PATH = Path(
    r"E:\Datasets\plant_seg"
)

# Project directories
PROJECT_ROOT = Path(__file__).resolve().parents[2]

BACKEND_ROOT = PROJECT_ROOT / "backend"

DATASET_OUTPUT_DIR = BACKEND_ROOT / "datasets"

CLASSIFICATION_MANIFEST_DIR = DATASET_OUTPUT_DIR / "manifests"

# Validate original dataset paths
def validate_dataset_paths():
    datasets = {
        "Agri-Foundation-145k": AGRI_DATASET_PATH,
        "PlantSeg": PLANTSEG_DATASET_PATH,
    }

    for name, path in datasets.items():
        if path.exists() and path.is_dir():
            print(f"{name}: Available at {path}")
        else:
            print(f"{name}: Dataset path not found: {path}")


if __name__ == "__main__":
    validate_dataset_paths()
