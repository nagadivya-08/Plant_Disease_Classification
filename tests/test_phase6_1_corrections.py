"""Tests for Phase 6.1 pre-training corrections (read-only; no training, no downloads)."""
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from baseline import build_baseline_model
from leafcg import config, dataset_config as dc
from leafcg.data import (PKSampler, adaptive_crop_scales, build_dataloader,
                         build_label_map, build_transforms,
                         build_weighted_sampler, collect_manifest_refs,
                         compute_accuracy_and_macro_recall,
                         compute_class_weights, load_curated_split,
                         load_library_manifest, multi_crop,
                         record_run_metadata, save_library_manifest,
                         select_curated_library)

CURATED_ROOT = dc.DEFAULT_WINDOWS_ROOT
NEEDS_DATASET = pytest.mark.skipif(
    not CURATED_ROOT.is_dir(),
    reason=f"Curated dataset not mounted at {CURATED_ROOT}",
)


def test_pksampler_sqrt_limits_singleton_repeats_and_respects_batch_bounds():
    # Synthetic imbalanced dataset mirroring curated extremes: 2 singletons + larger classes
    labels = [0, 1] + [2] * 50 + [3] * 200 + [4] * 1000
    pk_sqrt = PKSampler(labels, batch=16, k=4, sample_mode="sqrt", seed=42)
    pk_unif = PKSampler(labels, batch=16, k=4, sample_mode="uniform", seed=42)
    assert pk_sqrt.p * pk_sqrt.k <= 16
    assert pk_unif.p * pk_unif.k <= 16

    cnt_sqrt = Counter(labels[i] for b in pk_sqrt for i in b)
    cnt_unif = Counter(labels[i] for b in pk_unif for i in b)
    # Singletons must be sampled significantly less under sqrt than uniform
    assert cnt_sqrt[0] < cnt_unif[0]
    assert cnt_sqrt[1] < cnt_unif[1]
    assert cnt_sqrt[4] > cnt_unif[4]

    # Every batch preserves valid k positives per selected class and uses unique samples when >= k
    for b in pk_sqrt:
        assert len(b) == pk_sqrt.p * pk_sqrt.k
        by_c = Counter(labels[i] for i in b)
        assert all(v == pk_sqrt.k for v in by_c.values())
        for c in by_c:
            c_idxs = [i for i in b if labels[i] == c]
            if c >= 2:
                assert len(set(c_idxs)) == pk_sqrt.k

    # Edge cases: batch < k, batch == 1, single class, max_repeats_per_image
    pk_b3 = PKSampler(labels, batch=3, k=4, seed=0)
    assert len(next(iter(pk_b3))) <= 3
    pk_b1 = PKSampler(labels, batch=1, k=4, seed=0)
    assert len(next(iter(pk_b1))) == 1
    pk_1cls = PKSampler([0, 0, 0], batch=8, k=4, seed=0)
    assert len(next(iter(pk_1cls))) == 4
    pk_cap = PKSampler(labels, batch=16, k=4, max_repeats_per_image=8, seed=0)
    b_cap = list(pk_cap)
    assert len(b_cap) == len(pk_cap)


@NEEDS_DATASET
def test_pksampler_on_curated_train_singletons():
    train_rows = load_curated_split("train", CURATED_ROOT, verify_labels=False)
    lmap = build_label_map(train_rows, task="class_name")
    y = lmap.encode_rows(train_rows)
    pk_sqrt = PKSampler(y, batch=16, k=4, sample_mode="sqrt", seed=42)
    counts = Counter(y[i] for b in pk_sqrt for i in b)
    sing_a = lmap.encode("cabbage_cabbage_black_rot_bing_-_copy")
    sing_b = lmap.encode("carrot_cavity_spot")
    maj = lmap.encode("cassava_mosaic_disease")
    # Singletons dramatically below legacy ~550 repeats/epoch; majority gets much higher coverage
    assert counts[sing_a] < 150
    assert counts[sing_b] < 150
    assert counts[maj] > 2000


def test_model_specs_and_divisibility_validation():
    expected = {
        "resnet50": (224, None),
        "efficientnet_v2_s": (384, None),
        "convnext_tiny": (224, None),
        "vit_b_16": (224, 16),
        "leafcg_vit_b_16": (256, 16),
        "dinov2": (224, 14),
        "dinov3": (256, 16),
    }
    for name, (sz, patch) in expected.items():
        spec = config.get_model_spec(name)
        assert spec["image_size"] == sz
        assert spec["patch_size"] == patch
        tf = build_transforms("eval", model_name=name)
        img = Image.new("RGB", (300, 200), (80, 140, 70))
        out = tf(img)
        assert out.shape == (3, sz, sz)
        # Determinism check
        assert torch.equal(out, tf(img))

    # Validation constraints
    with pytest.raises(ValueError, match="exact image_size=224"):
        config.get_model_spec("vit_b_16", image_size=256)
    with pytest.raises(ValueError, match="exact image_size=256"):
        config.get_model_spec("leafcg_vit_b_16", image_size=224)
    with pytest.raises(ValueError, match="does not evenly divide"):
        config.get_model_spec("dinov2", image_size=256)
    assert config.get_model_spec("dinov2", image_size=518)["image_size"] == 518
    assert config.get_model_spec("dinov3", image_size=224)["image_size"] == 224


def test_baseline_model_builders_without_downloads():
    for name, sz in [("resnet50", 224), ("efficientnet_v2_s", 384),
                     ("convnext_tiny", 224), ("vit_b_16", 224)]:
        model, spec = build_baseline_model(name, num_classes=196, pretrained=False)
        model.eval()
        with torch.no_grad():
            logits = model(torch.randn(1, 3, sz, sz))
        assert logits.shape == (1, 196)
        assert spec["image_size"] == sz

    for ext in ("dinov2", "dinov3"):
        with pytest.raises(NotImplementedError):
            build_baseline_model(ext, num_classes=196, pretrained=False)


def test_class_weights_weighted_sampler_and_metrics():
    labels = [0] * 1 + [1] * 10 + [2] * 100 + [3] * 1000
    assert compute_class_weights(labels, 4, mode="none") is None
    for mode in ("sqrt_inv", "inverse", "effective_num"):
        w = compute_class_weights(labels, 4, mode=mode, max_ratio=20.0)
        assert w.shape == (4,)
        assert torch.isclose(w.mean(), torch.tensor(1.0), atol=1e-5)
        assert w[0] >= w[1] >= w[2] >= w[3] > 0
        assert (w.max() / w.min()).item() <= 20.001

    ws = build_weighted_sampler(labels, mode="sqrt", max_repeat_factor=10.0)
    assert len(list(ws)) == len(labels)

    acc, mr = compute_accuracy_and_macro_recall([0, 0, 1, 1, 2], [0, 1, 1, 1, 2])
    assert acc == pytest.approx(0.8)
    assert mr == pytest.approx((0.5 + 1.0 + 1.0) / 3)


def test_multicrop_tiny_image_safeguard():
    # Normal images stay completely untouched
    assert adaptive_crop_scales((256, 256)) == ((0.4, 1.0), (0.05, 0.4))
    assert adaptive_crop_scales((64, 100)) == ((0.4, 1.0), (0.05, 0.4))
    # Tiny image raises minimum crop scale so effective side >= 32px
    g_sc, l_sc = adaptive_crop_scales((36, 39))
    assert l_sc[0] > 0.05
    assert (36 * 39 * l_sc[0]) ** 0.5 >= 25.0
    assert g_sc[0] >= l_sc[0]
    tiny_img = Image.new("RGB", (36, 39), (50, 120, 40))
    big, small = multi_crop(tiny_img, image_size=256, local_crops=6, safe_tiny=True)
    assert big.shape == (2, 3, 256, 256)
    assert small.shape == (6, 3, 256, 256)
    assert torch.isfinite(big).all() and torch.isfinite(small).all()


@NEEDS_DATASET
def test_library_persistence_and_reproducibility_metadata(tmp_path):
    train_rows = load_curated_split("train", CURATED_ROOT, verify_labels=False)
    sample = train_rows[:10] + train_rows[5000:5010]
    lib, _, info = select_curated_library(sample, task="class_name", fraction=0.2, seed=42)
    refs = collect_manifest_refs(CURATED_ROOT, ("train", "validation", "test"))
    assert all(refs["manifests"][sp]["sha256"] for sp in ("train", "validation", "test"))

    lib_path = tmp_path / "class_name_library.json"
    save_library_manifest(lib_path, lib, info=info, dataset_root=CURATED_ROOT, manifest_refs=refs)
    loaded, payload = load_library_manifest(lib_path, dataset_root=CURATED_ROOT)
    assert len(loaded) == len(lib)
    assert [r["class_name"] for r in loaded] == [r["class_name"] for r in lib]
    assert [r["path"] for r in loaded] == [r["path"] for r in lib]
    assert payload["info"]["seed"] == 42

    meta_path = record_run_metadata(tmp_path, "ckl_meta.json", {"seed": 42, "task": "class_name"})
    assert meta_path.is_file()
