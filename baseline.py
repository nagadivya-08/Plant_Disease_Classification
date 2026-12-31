"""Supervised baselines using the shared curated train/validation/test manifests.

Curated Agri-Foundation-v1 (default):
    python baseline.py --model resnet50 --task class_name
    python baseline.py --model efficientnet_v2_s --task class_name --class-weights sqrt_inv
    python baseline.py --model convnext_tiny --task class_name
    python baseline.py --model vit_b_16 --task class_name

Legacy manifest mode:
    python baseline.py --no-curated --model efficientnet_v2_s --task disease
"""
import argparse
import json
import random
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models

from leafcg import config, dataset_config as dc
from leafcg.core import read_manifest
from leafcg.data import (build_dataloader, build_label_map,
                         collect_manifest_refs,
                         compute_accuracy_and_macro_recall,
                         compute_class_weights, load_curated_split,
                         record_run_metadata)

BASELINE_MODELS = (
    "resnet50",
    "efficientnet_v2_s",
    "convnext_tiny",
    "mobilenet_v2",
    "vit_b_16",
    "dinov2",
    "dinov3",
)


def _validate_task(task, use_curated):
    allowed = config.CURATED_TASKS if use_curated else config.TASKS
    if task not in allowed:
        extra = " (severity grading is excluded from the curated pipeline)" if task == "level" and use_curated else ""
        raise SystemExit(
            f"Unsupported task {task!r} for {'curated' if use_curated else 'legacy'} mode{extra}. "
            f"Allowed: {allowed}")


def build_baseline_model(model_name: str, num_classes: int, pretrained: bool = True):
    """Build a baseline backbone with a `num_classes` linear head.

    DINOv2/DINOv3 require external hub/transformers loading on Kaggle; this helper
    validates their preprocessing specs without triggering downloads.
    """
    spec = config.get_model_spec(model_name)
    name = spec["name"]
    weights = "DEFAULT" if pretrained else None
    if name in ("dinov2", "dinov3"):
        raise NotImplementedError(
            f"{name!r} uses external pretrained weights ({spec['backend']}). "
            f"Preprocessing spec is configured in leafcg/config.py (MODEL_SPECS[{name!r}]); "
            f"supply the backbone loader on Kaggle when loading {name} weights.")
    model = getattr(models, name)(weights=weights)
    if name == "resnet50":
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif name == "vit_b_16":
        model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
    else:
        # efficientnet_v2_s, convnext_tiny, mobilenet_v2
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    return model, spec


@torch.no_grad()
def _evaluate(model, loader, device, criterion=None):
    model.eval()
    preds, targets = [], []
    loss_sum, total = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        if criterion is not None:
            loss_sum += criterion(logits, y).item() * len(y)
        preds.extend(logits.argmax(1).cpu().tolist())
        targets.extend(y.cpu().tolist())
        total += len(y)
    acc, macro_recall = compute_accuracy_and_macro_recall(targets, preds)
    avg_loss = (loss_sum / total) if (criterion is not None and total > 0) else None
    return {"loss": avg_loss, "accuracy": acc, "macro_recall": macro_recall, "n": total}


def _save_ckpt(path, model, spec, task, label_map, seed, epoch, metrics,
               class_weight_mode, sampler, manifest_refs, dataset_root):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "model": spec["name"],
        "task": task,
        "model_spec": spec,
        "label_map": label_map.to_dict(),
        "seed": seed,
        "epoch": epoch,
        "metrics": metrics,
        "class_weight_mode": class_weight_mode,
        "sampler": sampler,
        "dataset_root": str(dataset_root) if dataset_root is not None else None,
        "manifest_refs": manifest_refs,
    }, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="efficientnet_v2_s", choices=list(BASELINE_MODELS))
    ap.add_argument("--image-size", type=int, default=None,
                    help="Optional override validated against model patch/exact constraints")
    ap.add_argument("--task", default=config.DEFAULT_CURATED_TASK)
    ap.add_argument("--use-curated", dest="use_curated", action="store_true", default=True)
    ap.add_argument("--no-curated", dest="use_curated", action="store_false")
    ap.add_argument("--dataset-root", default=None,
                    help="Curated dataset root (overrides LEAFCG_DATASET_ROOT)")
    ap.add_argument("--manifest", default="data/manifest.csv",
                    help="Legacy manifest path (used only with --no-curated)")
    ap.add_argument("--library", default="data/library.csv",
                    help="Legacy library path (used only with --no-curated)")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--class-weights", default="none",
                    choices=["none", "sqrt_inv", "inverse", "effective_num"])
    ap.add_argument("--sampler", default="default", choices=["default", "weighted"])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()
    _validate_task(a.task, a.use_curated)

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    spec = config.get_model_spec(a.model, image_size=a.image_size)
    manifest_refs = None
    root = None
    if a.use_curated:
        root = dc.resolve_dataset_root(a.dataset_root)
        train = load_curated_split("train", root, verify_labels=config.VERIFY_LABELS)
        val_all = load_curated_split("validation", root, verify_labels=config.VERIFY_LABELS)
        test_all = load_curated_split("test", root, verify_labels=config.VERIFY_LABELS)
        label_map = build_label_map(train, task=a.task)
        val_classes = {str(r[a.task]) for r in val_all}
        test_classes = {str(r[a.task]) for r in test_all}
        train_only_val = sorted(set(label_map.classes) - val_classes)
        train_only_test = sorted(set(label_map.classes) - test_classes)
        if train_only_val or train_only_test:
            print(f"Note: train-only classes absent from val={train_only_val}, test={train_only_test}")
        val = [r for r in val_all if str(r[a.task]) in label_map]
        test = [r for r in test_all if str(r[a.task]) in label_map]
        manifest_refs = collect_manifest_refs(root, ("train", "validation", "test"))
    else:
        train = read_manifest(a.manifest, "train") + read_manifest(a.library)
        label_map = build_label_map(train, task=a.task)
        val = [r for r in read_manifest(a.manifest, "val") if str(r[a.task]) in label_map]
        test = [r for r in read_manifest(a.manifest, "test") if str(r[a.task]) in label_map]
        train_only_val, train_only_test = [], []

    model, spec = build_baseline_model(a.model, len(label_map), pretrained=not a.no_pretrained)
    if a.image_size is not None:
        spec = config.get_model_spec(a.model, image_size=a.image_size)
    model.to(device)

    common_tf = dict(
        image_size=spec["image_size"],
        resize_size=spec["resize_size"],
        crop_size=spec["crop_size"],
        mean=spec["mean"],
        std=spec["std"],
        aspect_preserving=spec["aspect_preserving"],
    )
    train_dl = build_dataloader(
        train, mode="train", task=a.task, label_map=label_map,
        batch_size=a.batch, num_workers=a.workers, sampler=a.sampler,
        shuffle=(a.sampler == "default"), **common_tf,
    )
    val_dl = build_dataloader(
        val, mode="eval", task=a.task, label_map=label_map,
        batch_size=a.batch, num_workers=a.workers, shuffle=False, **common_tf,
    ) if val else None
    test_dl = build_dataloader(
        test, mode="eval", task=a.task, label_map=label_map,
        batch_size=a.batch, num_workers=a.workers, shuffle=False, **common_tf,
    )

    train_y = label_map.encode_rows(train)
    cls_w = compute_class_weights(train_y, len(label_map), mode=a.class_weights)
    criterion = nn.CrossEntropyLoss(weight=cls_w.to(device) if cls_w is not None else None)
    eval_criterion = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / f"{spec['name']}_{a.task}_best.pth"
    last_path = out_dir / f"{spec['name']}_{a.task}_last.pth"
    best_val_acc = -1.0
    history = []

    for epoch in range(1, a.epochs + 1):
        model.train()
        tr_loss_sum, tr_total = 0.0, 0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            opt.step()
            tr_loss_sum += loss.item() * len(y)
            tr_total += len(y)
        tr_loss = tr_loss_sum / max(1, tr_total)
        val_metrics = _evaluate(model, val_dl, device, eval_criterion) if val_dl else {
            "loss": None, "accuracy": None, "macro_recall": None, "n": 0}
        rec = {"epoch": epoch, "train_loss": tr_loss, "val": val_metrics}
        history.append(rec)
        print(f"epoch {epoch}: train_loss={tr_loss:.4f}  "
              f"val_acc={val_metrics['accuracy']}  val_macro_recall={val_metrics['macro_recall']}",
              flush=True)

        _save_ckpt(last_path, model, spec, a.task, label_map, a.seed, epoch, val_metrics,
                   a.class_weights, a.sampler, manifest_refs, root)
        score = val_metrics["accuracy"] if val_metrics["accuracy"] is not None else -tr_loss
        if score > best_val_acc:
            best_val_acc = score
            _save_ckpt(best_path, model, spec, a.task, label_map, a.seed, epoch, val_metrics,
                       a.class_weights, a.sampler, manifest_refs, root)

    # Evaluate best checkpoint on test split
    best_ckpt = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(best_ckpt["state_dict"])
    test_metrics = _evaluate(model, test_dl, device, eval_criterion)
    line = f"{spec['name']},{a.task},{test_metrics['accuracy']:.4f}\n"
    print(line)
    with open(out_dir / "baselines.csv", "a", encoding="utf-8") as fh:
        fh.write(line)

    record_run_metadata(out_dir, f"{spec['name']}_{a.task}_summary.json", {
        "model": spec["name"],
        "model_spec": spec,
        "task": a.task,
        "seed": a.seed,
        "epochs": a.epochs,
        "batch_size": a.batch,
        "lr": a.lr,
        "class_weights": a.class_weights,
        "sampler": a.sampler,
        "num_classes": len(label_map),
        "train_only_absent_from_val": train_only_val,
        "train_only_absent_from_test": train_only_test,
        "best_epoch": best_ckpt["epoch"],
        "best_val": best_ckpt["metrics"],
        "test": test_metrics,
        "best_checkpoint": str(best_path),
        "last_checkpoint": str(last_path),
        "manifest_refs": manifest_refs,
        "history": history,
    })


if __name__ == "__main__":
    main()
