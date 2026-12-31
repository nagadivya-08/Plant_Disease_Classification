"""Settings. 'paper' = stated in the article; 'chosen' = not reported, our choice."""
TASKS = ("plant", "disease", "level")
# Curated Agri-Foundation-v1 tasks (severity grading intentionally excluded)
CURATED_TASKS = ("class_name", "class_id", "crop", "disease")
DEFAULT_CURATED_TASK = "class_name"
USE_EXIF_TRANSPOSE = True
VERIFY_LABELS = True

IMAGE_SIZE = 256        # paper (LeafCG ViT-B/16 overlapping patches)
PATCH = 16              # paper
STRIDE = 11             # paper (overlapping patches)
LR = 4e-4               # paper, SGD with cosine annealing
EPOCHS = 150            # paper
EMA_MU = 0.996          # paper
TAU_S, TAU_T = 0.1, 0.04  # paper
LIBRARY_FRACTION = 0.05   # paper

ALPHA = 0.5             # chosen: global vs local similarity
LAMBDA = 1.0            # chosen: weight of triplet loss
MARGIN = 0.3            # chosen
TAU_CLS = 0.1           # chosen: temperature for similarity softmax
LORA_RANK = 4           # chosen
CENTER_RHO = 0.9        # chosen
LOCAL_CROPS = 6         # chosen
MIN_CROP_REF_PX = 64    # Phase 6.1: safeguard threshold for tiny images in MultiCrop
MIN_CROP_TARGET_PX = 32 # Phase 6.1: minimum effective crop side before resizing
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# Model-specific preprocessing specifications (verified against official weights metadata).
MODEL_SPECS = {
    "resnet50": {
        "family": "cnn",
        "image_size": 224,
        "resize_size": 232,
        "crop_size": 224,
        "mean": MEAN,
        "std": STD,
        "patch_size": None,
        "stride": None,
        "aspect_preserving": True,
        "require_exact_size": False,
        "backend": "torchvision",
    },
    "efficientnet_v2_s": {
        "family": "cnn",
        "image_size": 384,
        "resize_size": 384,
        "crop_size": 384,
        "mean": MEAN,
        "std": STD,
        "patch_size": None,
        "stride": None,
        "aspect_preserving": True,
        "require_exact_size": False,
        "backend": "torchvision",
    },
    "convnext_tiny": {
        "family": "cnn",
        "image_size": 224,
        "resize_size": 236,
        "crop_size": 224,
        "mean": MEAN,
        "std": STD,
        "patch_size": None,
        "stride": None,
        "aspect_preserving": True,
        "require_exact_size": False,
        "backend": "torchvision",
    },
    "mobilenet_v2": {
        "family": "cnn",
        "image_size": 224,
        "resize_size": 256,
        "crop_size": 224,
        "mean": MEAN,
        "std": STD,
        "patch_size": None,
        "stride": None,
        "aspect_preserving": True,
        "require_exact_size": False,
        "backend": "torchvision",
    },
    "vit_b_16": {
        "family": "vit",
        "image_size": 224,
        "resize_size": 256,
        "crop_size": 224,
        "mean": MEAN,
        "std": STD,
        "patch_size": 16,
        "stride": 16,
        "aspect_preserving": True,
        "require_exact_size": True,
        "backend": "torchvision",
    },
    "leafcg_vit_b_16": {
        "family": "vit",
        "image_size": 256,
        "resize_size": 256,
        "crop_size": 256,
        "mean": MEAN,
        "std": STD,
        "patch_size": 16,
        "stride": 11,
        "aspect_preserving": False,
        "require_exact_size": True,
        "backend": "leafcg",
    },
    "dinov2": {
        "family": "vit",
        "image_size": 224,
        "resize_size": 256,
        "crop_size": 224,
        "alt_image_sizes": (224, 518),
        "mean": MEAN,
        "std": STD,
        "patch_size": 14,
        "stride": 14,
        "aspect_preserving": True,
        "require_exact_size": False,
        "backend": "external_dinov2",
    },
    "dinov3": {
        "family": "vit",
        "image_size": 256,
        "resize_size": 256,
        "crop_size": 256,
        "alt_image_sizes": (224, 256),
        "mean": MEAN,  # Web/LVD-1689M checkpoints; SAT checkpoints require custom stats
        "std": STD,
        "patch_size": 16,
        "stride": 16,
        "aspect_preserving": True,
        "require_exact_size": False,
        "backend": "external_dinov3",
    },
}

MODEL_ALIASES = {
    "dinov2_vits14": "dinov2",
    "dinov2_vitb14": "dinov2",
    "dinov2_vitl14": "dinov2",
    "dinov3_vits16": "dinov3",
    "dinov3_vitb16": "dinov3",
    "dinov3_vitl16": "dinov3",
    "torchvision_vit_b_16": "vit_b_16",
}


def get_model_spec(model_name: str, image_size=None) -> dict:
    """Return a validated copy of the preprocessing spec for `model_name`."""
    key = MODEL_ALIASES.get(str(model_name).lower(), str(model_name).lower())
    if key not in MODEL_SPECS:
        valid = ", ".join(sorted(list(MODEL_SPECS) + list(MODEL_ALIASES)))
        raise ValueError(f"Unknown model {model_name!r}. Valid models: {valid}")
    spec = dict(MODEL_SPECS[key])
    spec["name"] = key
    if image_size is not None:
        sz = int(image_size)
        if spec.get("require_exact_size") and sz != spec["image_size"]:
            raise ValueError(
                f"Model {key!r} requires exact image_size={spec['image_size']}, got {sz}.")
        patch = spec.get("patch_size")
        if patch and sz % patch != 0:
            raise ValueError(
                f"Model {key!r} patch_size={patch} does not evenly divide image_size={sz}.")
        spec["image_size"] = sz
        spec["crop_size"] = sz
        spec["resize_size"] = max(sz, spec["resize_size"]) if spec["aspect_preserving"] else sz
    return spec
