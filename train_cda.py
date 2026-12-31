"""Stage II, Cross-Domain Adapter: teacher-student self-distillation on unlabeled images.

Curated Agri-Foundation-v1 (filter train split by target domain sources, no re-split):
    python train_cda.py --task class_name --unlabeled-sources plantdoc,plantwild

Or provide an external folder of unlabeled leaf images:
    python train_cda.py --task class_name --unlabeled path/to/unlabeled

Legacy manifest mode:
    python train_cda.py --no-curated --task disease
"""
import argparse
import copy
import random
from pathlib import Path

import torch
import torch.nn.functional as F

from leafcg import config, dataset_config as dc
from leafcg.core import read_manifest
from leafcg.data import (build_dataloader, collect_manifest_refs,
                         load_curated_split, record_run_metadata)
from leafcg.lora import add_lora, merge_lora
from leafcg.model import load_encoder, save_encoder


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
    ap.add_argument("--unlabeled-sources", default="",
                    help="Comma-separated source_dataset values from curated train split (e.g. plantdoc,plantwild)")
    ap.add_argument("--manifest", default="data/manifest.csv",
                    help="Legacy manifest path (used only with --no-curated)")
    ap.add_argument("--unlabeled", help="Folder of extra unlabeled leaf images")
    ap.add_argument("--mode", default="lora", choices=["lora", "full"])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=4)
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

    sources = []
    manifest_refs = None
    if a.unlabeled:
        rows = [{"path": str(p)} for p in Path(a.unlabeled).rglob("*")
                if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    elif a.use_curated:
        sources = [s.strip() for s in a.unlabeled_sources.split(",") if s.strip()]
        if not sources:
            raise SystemExit(
                "Curated mode has no 'unlabeled' split. Pass --unlabeled <folder> or "
                "--unlabeled-sources plantdoc,plantwild (selects domain subset from train without re-splitting).")
        root = dc.resolve_dataset_root(a.dataset_root)
        rows = load_curated_split("train", root, verify_labels=config.VERIFY_LABELS, sources=sources)
        manifest_refs = collect_manifest_refs(root, ("train", "validation", "test"))
    else:
        rows = read_manifest(a.manifest, "unlabeled")
    if not rows:
        raise SystemExit("No unlabeled images found. Use --unlabeled folder, --unlabeled-sources, or --rare-below.")

    student, ckpt = load_encoder(f"{a.out}/{a.task}.pth", device)
    teacher = copy.deepcopy(student)
    if a.mode == "lora":
        s_params, t_params = add_lora(student), add_lora(teacher)
        with torch.no_grad():
            for s, t in zip(s_params, t_params):
                t.copy_(s)
    else:
        teacher.requires_grad_(False)
        s_params, t_params = list(student.vit.parameters()), list(teacher.vit.parameters())
    student.eval()
    teacher.eval()
    opt = torch.optim.SGD(s_params, lr=a.lr, momentum=0.9)
    loader = build_dataloader(rows, mode="multicrop", batch_size=a.batch,
                              num_workers=a.workers, shuffle=True, safe_tiny=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs * len(loader))
    center = None

    for epoch in range(1, a.epochs + 1):
        total = 0.0
        for big, small in loader:
            with torch.no_grad():
                t = teacher(big.flatten(0, 1).to(device))[0]             # eq. 5
                if center is None:
                    center = t.mean(0)
                # eq. 7; the running mean is subtracted (as in DINO) to prevent collapse
                p_t = F.softmax((t - center) / config.TAU_T, -1)
                p_t = p_t.view(len(big), big.shape[1], -1).mean(1)
            s = student(small.flatten(0, 1).to(device))[0]
            log_s = F.log_softmax(s / config.TAU_S, -1).view(len(small), small.shape[1], -1)
            loss = -(p_t[:, None] * log_s).sum(-1).mean()                # eq. 10
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            with torch.no_grad():
                for tp, sp in zip(t_params, s_params):                   # eq. 4
                    tp.mul_(config.EMA_MU).add_(sp, alpha=1 - config.EMA_MU)
                center = config.CENTER_RHO * center + (1 - config.CENTER_RHO) * t.mean(0)  # eq. 8
            total += loss.item()
        print(f"epoch {epoch}: align loss {total / len(loader):.4f}", flush=True)

    if a.mode == "lora":
        merge_lora(teacher)
    suffix = "cda" if a.mode == "lora" else "full"
    name = f"{a.out}/{a.task}_{suffix}.pth"
    meta = {k: ckpt[k] for k in ("dataset_source", "label_map", "library_info",
                                 "library_ref", "model_spec", "manifest_refs") if k in ckpt}
    meta["cda_seed"] = a.seed
    meta["cda_mode"] = a.mode
    if manifest_refs is not None:
        meta["manifest_refs"] = manifest_refs
    save_encoder(name, teacher, a.task, ckpt["alpha"], meta=meta)
    record_run_metadata(a.out, f"{a.task}_{suffix}_run_meta.json", {
        "stage": "cda",
        "task": a.task,
        "mode": a.mode,
        "seed": a.seed,
        "epochs": a.epochs,
        "batch_size": a.batch,
        "lr": a.lr,
        "unlabeled_count": len(rows),
        "unlabeled_sources": sources,
        "safe_tiny_multicrop": True,
        "local_crops": config.LOCAL_CROPS,
        "checkpoint": name,
        "library_ref": meta.get("library_ref"),
        "manifest_refs": meta.get("manifest_refs"),
    })
    print("Saved", name)


if __name__ == "__main__":
    main()
