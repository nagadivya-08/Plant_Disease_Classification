"""Stage I, Common Knowledge Learner: one encoder per task.

Curated Agri-Foundation-v1 (default):
    python train_ckl.py --task class_name

Legacy manifest mode:
    python train_ckl.py --no-curated --task disease
"""
import argparse
import random
from pathlib import Path

import torch
import torch.nn.functional as F

from leafcg import config, dataset_config as dc
from leafcg.core import mlc_score, read_manifest
from leafcg.data import (build_dataloader, build_label_map,
                         collect_manifest_refs, encode, load_curated_split,
                         record_run_metadata, save_library_manifest,
                         select_curated_library)
from leafcg.model import Encoder, save_encoder


def class_logits(sims, lib_y, n_classes, tau):
    """Softmax over library similarities, summed per class (in log space)."""
    member = F.one_hot(lib_y, n_classes).T.bool()                      # C x L
    s = (sims / tau).unsqueeze(1).masked_fill(~member[None], float("-inf"))
    return torch.logsumexp(s, dim=2)                                   # B x C


def triplet_loss(g, y, margin):
    """Batch-hard triplet loss on cosine distance."""
    dist = 1 - g @ g.T
    same = y[:, None] == y[None, :]
    pos = dist.masked_fill(~same, -1).max(1).values
    neg = dist.masked_fill(same, 3).min(1).values
    return F.relu(pos - neg + margin).mean()


def _validate_task(task, use_curated):
    allowed = config.CURATED_TASKS if use_curated else config.TASKS
    if task not in allowed:
        extra = " (severity grading is excluded from the curated pipeline)" if task == "level" and use_curated else ""
        raise SystemExit(
            f"Unsupported task {task!r} for {'curated' if use_curated else 'legacy'} mode{extra}. "
            f"Allowed: {allowed}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default=config.DEFAULT_CURATED_TASK)
    ap.add_argument("--use-curated", dest="use_curated", action="store_true", default=True)
    ap.add_argument("--no-curated", dest="use_curated", action="store_false")
    ap.add_argument("--dataset-root", default=None,
                    help="Curated dataset root (overrides LEAFCG_DATASET_ROOT)")
    ap.add_argument("--library-fraction", type=float, default=config.LIBRARY_FRACTION)
    ap.add_argument("--pk-mode", default="sqrt", choices=["sqrt", "uniform"],
                    help="PKSampler class selection strategy (default: sqrt to limit singleton repeats)")
    ap.add_argument("--pk-max-repeats", type=int, default=None,
                    help="Optional soft cap on draws per image per epoch in PKSampler")
    ap.add_argument("--manifest", default="data/manifest.csv",
                    help="Legacy manifest path (used only with --no-curated)")
    ap.add_argument("--library", default="data/library.csv",
                    help="Legacy library path (used only with --no-curated)")
    ap.add_argument("--arch", default="vit_b_16", choices=["vit_b_16", "tiny"])
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--epochs", type=int, default=config.EPOCHS)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=config.LR)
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

    lib_info = None
    manifest_refs = None
    root = None
    if a.use_curated:
        root = dc.resolve_dataset_root(a.dataset_root)
        train_all = load_curated_split("train", root, verify_labels=config.VERIFY_LABELS)
        val_all = load_curated_split("validation", root, verify_labels=config.VERIFY_LABELS)
        library, train, lib_info = select_curated_library(
            train_all, task=a.task, fraction=a.library_fraction, seed=a.seed,
            share_singleton_groups=True)
        label_map = build_label_map(library, task=a.task)
        val_classes = {str(r[a.task]) for r in val_all}
        train_only = sorted(set(label_map.classes) - val_classes)
        if train_only:
            print(f"Note: {len(train_only)} train-only class(es) absent from validation: {train_only}")
        if lib_info["shared_with_library_classes"]:
            print(f"Note: {len(lib_info['shared_with_library_classes'])} single-group class(es) "
                  f"shared between library and train: {lib_info['shared_with_library_classes']}")
        val = [r for r in val_all if str(r[a.task]) in label_map]
        manifest_refs = collect_manifest_refs(root, ("train", "validation", "test"))
    else:
        library = read_manifest(a.library)
        label_map = build_label_map(library, task=a.task)
        train = [r for r in read_manifest(a.manifest, "train") if str(r[a.task]) in label_map]
        val = [r for r in read_manifest(a.manifest, "val") if str(r[a.task]) in label_map]

    if not train or not val or len(label_map) < 2:
        raise SystemExit("Need train and val images and at least two classes.")

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    library_ref_path = out_dir / f"{a.task}_library.json"
    if a.use_curated:
        save_library_manifest(library_ref_path, library, info=lib_info,
                              dataset_root=root, manifest_refs=manifest_refs)

    model_spec = config.get_model_spec("leafcg_vit_b_16")
    lib_y = torch.tensor(label_map.encode_rows(library), device=device)
    loader = build_dataloader(
        train, mode="train", task=a.task, label_map=label_map,
        batch_size=a.batch, num_workers=a.workers, sampler="pk",
        sample_mode=a.pk_mode, max_repeats_per_image=a.pk_max_repeats,
        seed=a.seed,
    )

    enc = Encoder(a.arch, pretrained=not a.no_pretrained).to(device)
    opt = torch.optim.SGD(enc.parameters(), lr=a.lr, momentum=0.9, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    meta = {
        "dataset_source": "curated" if a.use_curated else "legacy",
        "arch": a.arch,
        "seed": a.seed,
        "pk_mode": a.pk_mode,
        "pk_max_repeats": a.pk_max_repeats,
        "model_spec": model_spec,
        "label_map": label_map.to_dict(),
    }
    if lib_info is not None:
        meta["library_info"] = lib_info
        meta["library_ref"] = str(library_ref_path)
    if manifest_refs is not None:
        meta["manifest_refs"] = manifest_refs

    best = -1.0
    lib_g, _, lib_m = encode(enc, library, device, a.batch, a.workers)
    for epoch in range(1, a.epochs + 1):
        enc.train()
        total = 0.0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            g, q, _ = enc.embed(x)
            logits = class_logits(mlc_score(g, q, lib_g, lib_m, config.ALPHA),
                                  lib_y, len(label_map), config.TAU_CLS)
            loss = F.cross_entropy(logits, y) + config.LAMBDA * triplet_loss(g, y, config.MARGIN)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0)
            opt.step()
            total += loss.item()
        sched.step()
        lib_g, _, lib_m = encode(enc, library, device, a.batch, a.workers)
        g, q, _ = encode(enc, val, device, a.batch, a.workers)
        nearest = mlc_score(g, q, lib_g, lib_m, config.ALPHA).argmax(1)
        truth = torch.tensor(label_map.encode_rows(val), device=device)
        acc = (lib_y[nearest] == truth).float().mean().item()
        print(f"epoch {epoch}: loss {total / len(loader):.4f}  val acc {acc:.4f}", flush=True)
        if acc > best:
            best = acc
            save_encoder(out_dir / f"{a.task}.pth", enc, a.task, config.ALPHA, meta=meta)

    record_run_metadata(out_dir, f"{a.task}_run_meta.json", {
        "stage": "ckl",
        "task": a.task,
        "arch": a.arch,
        "seed": a.seed,
        "epochs": a.epochs,
        "batch_size": a.batch,
        "lr": a.lr,
        "pk_mode": a.pk_mode,
        "pk_max_repeats": a.pk_max_repeats,
        "best_val_acc": best,
        "model_spec": model_spec,
        "library_info": lib_info,
        "library_ref": str(library_ref_path) if a.use_curated else None,
        "manifest_refs": manifest_refs,
    })
    print("Best validation accuracy:", round(best, 4))


if __name__ == "__main__":
    main()
