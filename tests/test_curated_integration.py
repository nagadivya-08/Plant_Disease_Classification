"""Read-only integration tests for Agri-Foundation-v1 (curated) + LeafCG_Project.

Never modifies dataset files, labels, class IDs, splits, or existing checkpoints.
Never starts model training.
"""
from collections import Counter
from pathlib import Path

import pytest
import torch
from PIL import Image

from leafcg import config, dataset_config as dc
from leafcg.data import (LabelMapper, build_dataloader, build_label_map,
                         load_curated_split, open_rgb, select_curated_library,
                         validate_curated_dataset)
from leafcg.model import Encoder, save_encoder
from leafcg.predictor import Predictor

CURATED_ROOT = dc.DEFAULT_WINDOWS_ROOT
NEEDS_DATASET = pytest.mark.skipif(
    not CURATED_ROOT.is_dir(),
    reason=f"Curated dataset not mounted at {CURATED_ROOT}",
)


def test_dataset_config_priority(monkeypatch, tmp_path):
    monkeypatch.delenv("LEAFCG_DATASET_ROOT", raising=False)
    monkeypatch.delenv("AGRI_DATASET_ROOT", raising=False)
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)
    monkeypatch.delenv("KAGGLE_URL_BASE", raising=False)

    # Windows default when nothing else is set
    assert dc.resolve_dataset_root() == dc.DEFAULT_WINDOWS_ROOT

    # Kaggle environment auto-detection
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Interactive")
    assert dc.resolve_dataset_root() == dc.DEFAULT_KAGGLE_ROOT

    # AGRI_DATASET_ROOT overrides Kaggle auto-detect
    alt = tmp_path / "agri"
    monkeypatch.setenv("AGRI_DATASET_ROOT", str(alt))
    assert dc.resolve_dataset_root() == alt

    # LEAFCG_DATASET_ROOT overrides AGRI_DATASET_ROOT
    primary = tmp_path / "leafcg"
    monkeypatch.setenv("LEAFCG_DATASET_ROOT", str(primary))
    assert dc.resolve_dataset_root() == primary

    # Explicit override wins over everything
    explicit = tmp_path / "explicit"
    assert dc.resolve_dataset_root(explicit) == explicit

    # Split alias normalization
    assert dc.normalize_split("val") == "validation"
    assert dc.normalize_split("validation") == "validation"
    assert dc.normalize_split("test") == "test"
    assert dc.normalize_split("train") == "train"
    with pytest.raises(ValueError):
        dc.normalize_split("unseen_invalid")

    # POSIX relative path resolution
    resolved = Path(dc.resolve_image_path("train/images/apple_scab/a.jpg", tmp_path))
    assert resolved == tmp_path / "train" / "images" / "apple_scab" / "a.jpg"


def test_severity_excluded_from_curated_pipeline():
    assert "level" not in config.CURATED_TASKS
    assert config.DEFAULT_CURATED_TASK == "class_name"
    with pytest.raises(ValueError, match="Unsupported task"):
        Predictor(dataset_source="curated", tasks=("level",), library_rows=[])


@NEEDS_DATASET
def test_curated_manifests_integrity_and_counts():
    summary = validate_curated_dataset(CURATED_ROOT, check_exists="sample")
    assert summary["counts"] == {"train": 97060, "validation": 20834, "test": 20818}
    assert summary["total"] == 138712
    assert summary["num_classes"] == 196
    assert summary["class_id_min"] == 0
    assert summary["class_id_max"] == 214
    assert summary["class_ids_contiguous"] is False
    assert summary["bijection_ok"] is True
    assert summary["val_classes_not_in_train"] == []
    assert summary["test_classes_not_in_train"] == []
    assert summary["train_only_classes"] == list(dc.TRAIN_ONLY_CLASSES)


@NEEDS_DATASET
def test_reversible_label_mapper_preserves_original_ids():
    train_rows = load_curated_split("train", CURATED_ROOT, verify_labels=False)
    for task in ("class_name", "class_id"):
        lmap = build_label_map(train_rows, task=task)
        assert len(lmap) == 196
        assert sorted(lmap.label_to_idx.values()) == list(range(196))
        # Round-trip check against serialization
        restored = LabelMapper.from_dict(lmap.to_dict())
        for idx in range(196):
            lbl = restored.decode(idx)
            assert restored.encode(lbl) == idx
            cid = restored.decode_class_id(idx)
            cname = restored.decode_class_name(idx)
            assert restored.class_id_to_name[cid] == cname
            assert restored.class_name_to_id[cname] == cid
    # Verify a missing quarantined ID is not silently added
    lmap_id = build_label_map(train_rows, task="class_id")
    assert "6" not in lmap_id
    assert lmap_id.class_id_to_idx.get(6) is None


@NEEDS_DATASET
def test_library_selection_respects_dup_groups_and_singletons():
    train_rows = load_curated_split("train", CURATED_ROOT, verify_labels=False)
    lib, rest, info = select_curated_library(
        train_rows, task="class_name", fraction=0.05, seed=42, share_singleton_groups=True)
    assert info["num_classes"] == 196
    # Every train class (including singletons and train-only classes) is in both lib and rest
    assert len({r["class_name"] for r in lib}) == 196
    assert len({r["class_name"] for r in rest}) == 196
    # No duplicate_group_id crosses between library and rest for non-shared classes
    shared = set(info["shared_with_library_classes"])
    lib_dups = {r["duplicate_group_id"] for r in lib
                if r["duplicate_group_id"] and r["class_name"] not in shared}
    rest_dups = {r["duplicate_group_id"] for r in rest
                 if r["duplicate_group_id"] and r["class_name"] not in shared}
    assert not (lib_dups & rest_dups)
    # Singletons are safely shared instead of dropped
    assert "cabbage_cabbage_black_rot_bing_-_copy" in shared
    assert "carrot_cavity_spot" in shared
    # Every returned path stays inside curated train/
    assert all("/train/images/" in r["path"].replace("\\", "/") for r in lib)


@NEEDS_DATASET
def test_phase6_dataloaders_and_label_alignment():
    train_rows = load_curated_split("train", CURATED_ROOT, verify_labels=False)
    val_rows = load_curated_split("val", CURATED_ROOT, verify_labels=False)
    test_rows = load_curated_split("test", CURATED_ROOT, verify_labels=False)
    lmap = build_label_map(train_rows, task="class_name")

    # Sample rows across classes including singletons, EXIF-rotated, and non-RGB
    sample_train = train_rows[:8]
    sample_train += [r for r in train_rows if r["class_name"] in dc.TRAIN_ONLY_CLASSES][:4]
    sample_train += [r for r in train_rows if r["exif_orientation"] not in ("", "1")][:2]
    sample_train += [r for r in train_rows if r["mode"] in ("RGBA", "CMYK")][:2]

    dl_eval = build_dataloader(sample_train, mode="eval", task="class_name", label_map=lmap,
                               batch_size=len(sample_train), num_workers=0, shuffle=False)
    xb, yb = next(iter(dl_eval))
    assert xb.shape == (len(sample_train), 3, config.IMAGE_SIZE, config.IMAGE_SIZE)
    assert torch.isfinite(xb).all()
    for row, yi in zip(sample_train, yb.tolist()):
        assert lmap.decode(yi) == row["class_name"]
        assert lmap.decode_class_id(yi) == int(row["class_id"])

    # Verify val and test batches resolve and match labels
    for sp_rows in (val_rows[:4], test_rows[:4]):
        dl = build_dataloader(sp_rows, mode="eval", task="class_name", label_map=lmap,
                              batch_size=4, num_workers=0, shuffle=False)
        x, y = next(iter(dl))
        assert x.shape == (4, 3, config.IMAGE_SIZE, config.IMAGE_SIZE)
        assert [lmap.decode(i) for i in y.tolist()] == [r["class_name"] for r in sp_rows]

    # PKSampler works cleanly even with singleton classes
    dl_pk = build_dataloader(sample_train, mode="train", task="class_name", label_map=lmap,
                             batch_size=8, num_workers=0, sampler="pk", k=4)
    xp, yp = next(iter(dl_pk))
    assert xp.shape == (8, 3, config.IMAGE_SIZE, config.IMAGE_SIZE)
    assert all(c == 4 for c in Counter(yp.tolist()).values())

    # CDA MultiCrop pipeline works on curated domain subsets (no re-split)
    cda_rows = load_curated_split("train", CURATED_ROOT, verify_labels=False,
                                  sources=["plantdoc", "plantwild"])
    assert len(cda_rows) > 0
    assert {r["source_dataset"] for r in cda_rows} <= {"plantdoc", "plantwild"}
    dl_mc = build_dataloader(cda_rows[:2], mode="multicrop", batch_size=2,
                             num_workers=0, shuffle=False)
    big, small = next(iter(dl_mc))
    assert big.shape == (2, 2, 3, config.IMAGE_SIZE, config.IMAGE_SIZE)
    assert small.shape == (2, config.LOCAL_CROPS, 3, config.IMAGE_SIZE, config.IMAGE_SIZE)


@NEEDS_DATASET
def test_curated_predictor_uses_temp_checkpoint_without_touching_outputs(tmp_path):
    train_rows = load_curated_split("train", CURATED_ROOT, verify_labels=False)
    sample = train_rows[:3] + train_rows[5000:5003]
    lmap = build_label_map(sample, task="class_name")
    enc = Encoder("tiny", pretrained=False)
    save_encoder(tmp_path / "class_name.pth", enc, "class_name", config.ALPHA,
                 meta={"dataset_source": "curated", "label_map": lmap.to_dict()})
    pred = Predictor(out=tmp_path, suffix="", tasks=("class_name",),
                     library_rows=sample, dataset_source="curated",
                     dataset_root=CURATED_ROOT)
    img = open_rgb(sample[0]["path"])
    assert isinstance(img, Image.Image) and img.mode == "RGB"
    res = pred.predict(img)
    assert set(res.keys()) == {"class_name"}
    entry = res["class_name"]
    assert entry["label"] in lmap
    assert entry["class_id"] == lmap.class_name_to_id[entry["label"]]
    assert entry["heatmap"].shape == (enc.side, enc.side)
    assert Path(entry["match"]).is_file()
