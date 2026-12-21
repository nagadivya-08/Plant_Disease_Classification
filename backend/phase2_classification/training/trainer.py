"""Shared architecture-agnostic Trainer with AMP, early stopping, and history logging."""

from __future__ import annotations

import csv
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, precision_score, recall_score
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from ..data.dataset import collect_corrupt_records
from ..utils.checkpoint import count_parameters, get_checkpoint_size_mb, load_checkpoint, save_checkpoint


def _resolve_amp_dtype(dtype_name: str) -> torch.dtype:
    name = str(dtype_name).lower()
    if name == "bfloat16":
        return torch.bfloat16
    return torch.float16


class Trainer:
    """Reusable training and validation engine for all Phase 2 classification models."""

    def __init__(
        self,
        model: nn.Module,
        model_name: str,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[Any],
        device: torch.device,
        class_to_idx: Dict[str, int],
        config: Dict[str, Any],
        output_dirs: Dict[str, Path],
        logger: logging.Logger,
    ) -> None:
        self.model = model.to(device)
        self.model_name = model_name
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.class_to_idx = class_to_idx
        self.num_classes = len(class_to_idx)
        self.config = config
        self.output_dirs = output_dirs
        self.logger = logger

        tcfg = config["training"]
        self.epochs = int(tcfg.get("epochs", 20))
        self.grad_accum_steps = max(1, int(tcfg.get("grad_accum_steps", 1)))
        self.max_grad_norm = float(tcfg.get("max_grad_norm", 1.0))
        self.use_amp = bool(tcfg.get("mixed_precision", True)) and device.type == "cuda"
        self.amp_dtype = _resolve_amp_dtype(tcfg.get("amp_dtype", "float16"))
        self.monitor_metric = str(tcfg.get("monitor_metric", "val_macro_f1"))
        self.monitor_mode = str(tcfg.get("monitor_mode", "max"))
        self.patience = int(tcfg.get("early_stopping_patience", 5))
        self.min_delta = float(tcfg.get("early_stopping_min_delta", 0.0005))
        self.log_interval = int(tcfg.get("log_interval_steps", 100))
        self.save_last = bool(tcfg.get("save_last_checkpoint", True))

        # GradScaler is needed for float16 AMP (not for bfloat16 or CPU)
        use_scaler = self.use_amp and self.amp_dtype == torch.float16
        self.scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

        self.ckpt_dir = self.output_dirs["checkpoints"] / model_name
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.best_ckpt_path = self.ckpt_dir / "best_model.pt"
        self.last_ckpt_path = self.ckpt_dir / "last_model.pt"
        self.history_csv_path = self.output_dirs["histories"] / f"{model_name}_history.csv"
        self.history_json_path = self.output_dirs["histories"] / f"{model_name}_history.json"

        self.best_score = -float("inf") if self.monitor_mode == "max" else float("inf")
        self.best_epoch = 0
        self.epochs_without_improvement = 0
        self.history: List[Dict[str, Any]] = []

    def _is_improvement(self, current: float) -> bool:
        if self.monitor_mode == "max":
            return current > (self.best_score + self.min_delta)
        return current < (self.best_score - self.min_delta)

    def _train_one_epoch(self, loader: DataLoader, epoch: int) -> Dict[str, float]:
        self.model.train()
        running_loss = 0.0
        total_samples = 0
        correct = 0
        self.optimizer.zero_grad(set_to_none=True)

        pbar = tqdm(loader, desc=f"[{self.model_name}] Train {epoch}/{self.epochs}", leave=False)
        for step, batch in enumerate(pbar, start=1):
            if batch is None:
                continue
            images, targets = batch[0].to(self.device, non_blocking=True), batch[1].to(self.device, non_blocking=True)
            bs = images.size(0)

            with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
                logits = self.model(images)
                loss = self.criterion(logits, targets) / self.grad_accum_steps

            self.scaler.scale(loss).backward()

            if step % self.grad_accum_steps == 0 or step == len(loader):
                if self.max_grad_norm > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)

            batch_loss = float(loss.item() * self.grad_accum_steps)
            running_loss += batch_loss * bs
            total_samples += bs
            preds = logits.detach().argmax(dim=1)
            correct += int((preds == targets).sum().item())

            if step % self.log_interval == 0:
                pbar.set_postfix(loss=f"{running_loss / max(total_samples, 1):.4f}")

        avg_loss = running_loss / max(total_samples, 1)
        acc = correct / max(total_samples, 1)
        return {"train_loss": avg_loss, "train_acc": acc, "train_samples": float(total_samples)}

    @torch.no_grad()
    def _validate_one_epoch(self, loader: DataLoader, epoch: int) -> Dict[str, float]:
        self.model.eval()
        running_loss = 0.0
        total_samples = 0
        all_preds: List[np.ndarray] = []
        all_targets: List[np.ndarray] = []

        pbar = tqdm(loader, desc=f"[{self.model_name}] Val   {epoch}/{self.epochs}", leave=False)
        for batch in pbar:
            if batch is None:
                continue
            images, targets = batch[0].to(self.device, non_blocking=True), batch[1].to(self.device, non_blocking=True)
            bs = images.size(0)

            with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
                logits = self.model(images)
                loss = self.criterion(logits, targets)

            running_loss += float(loss.item()) * bs
            total_samples += bs
            all_preds.append(logits.argmax(dim=1).cpu().numpy())
            all_targets.append(targets.cpu().numpy())

        y_pred = np.concatenate(all_preds) if all_preds else np.array([], dtype=np.int64)
        y_true = np.concatenate(all_targets) if all_targets else np.array([], dtype=np.int64)

        avg_loss = running_loss / max(total_samples, 1)
        acc = float((y_pred == y_true).mean()) if len(y_true) else 0.0
        macro_p = float(precision_score(y_true, y_pred, average="macro", zero_division=0)) if len(y_true) else 0.0
        macro_r = float(recall_score(y_true, y_pred, average="macro", zero_division=0)) if len(y_true) else 0.0
        macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0)) if len(y_true) else 0.0
        weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0)) if len(y_true) else 0.0

        return {
            "val_loss": avg_loss,
            "val_acc": acc,
            "val_macro_precision": macro_p,
            "val_macro_recall": macro_r,
            "val_macro_f1": macro_f1,
            "val_weighted_f1": weighted_f1,
            "val_samples": float(total_samples),
        }

    def _save_history(self) -> None:
        if not self.history:
            return
        with open(self.history_csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(self.history[0].keys()))
            writer.writeheader()
            writer.writerows(self.history)
        payload = {
            "model_name": self.model_name,
            "best_epoch": self.best_epoch,
            "monitor_metric": self.monitor_metric,
            "best_score": self.best_score,
            "params": count_parameters(self.model),
            "best_checkpoint_mb": get_checkpoint_size_mb(self.best_ckpt_path),
            "epochs": self.history,
        }
        self.history_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _load_existing_history(self, max_epoch: int) -> List[Dict[str, Any]]:
        """Load prior training history up to `max_epoch` when resuming."""
        records: List[Dict[str, Any]] = []
        if self.history_json_path.exists():
            try:
                payload = json.loads(self.history_json_path.read_text(encoding="utf-8"))
                epochs_raw = payload.get("epochs", [])
                records = [r for r in epochs_raw if int(r.get("epoch", 0)) <= max_epoch]
            except Exception as exc:
                self.logger.warning("Failed to load history JSON %s: %s", self.history_json_path, exc)
        elif self.history_csv_path.exists():
            try:
                with open(self.history_csv_path, "r", encoding="utf-8", newline="") as f:
                    for row in csv.DictReader(f):
                        ep = int(float(row["epoch"]))
                        if ep <= max_epoch:
                            parsed = {}
                            for k, v in row.items():
                                parsed[k] = int(v) if k == "epoch" else float(v)
                            records.append(parsed)
            except Exception as exc:
                self.logger.warning("Failed to load history CSV %s: %s", self.history_csv_path, exc)
        records.sort(key=lambda r: int(r["epoch"]))
        return records

    def _is_better_raw(self, candidate: float, reference: float) -> bool:
        if self.monitor_mode == "max":
            return candidate > reference
        return candidate < reference

    def _restore_resume_state(self, resume_from: Path) -> int:
        """Restore model, optimizer, scheduler, scaler, history, best score, and patience."""
        ckpt = load_checkpoint(
            resume_from,
            self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            scaler=self.scaler,
            map_location=self.device,
        )
        resumed_epoch = int(ckpt.get("epoch", 0))
        start_epoch = resumed_epoch + 1

        # 1. Restore prior training history up to resumed_epoch
        self.history = self._load_existing_history(max_epoch=resumed_epoch)
        if self.history and int(self.history[-1]["epoch"]) != resumed_epoch:
            self.logger.warning(
                "History/checkpoint mismatch on resume: last history epoch=%d, checkpoint epoch=%d.",
                int(self.history[-1]["epoch"]), resumed_epoch,
            )

        # 2. Restore best_score, best_epoch, and epochs_without_improvement
        extra = ckpt.get("extra_state") or {}
        if (
            "best_score" in extra
            and "best_epoch" in extra
            and "epochs_without_improvement" in extra
        ):
            self.best_score = float(extra["best_score"])
            self.best_epoch = int(extra["best_epoch"])
            self.epochs_without_improvement = int(extra["epochs_without_improvement"])
        else:
            # Backward-compatible fallback for checkpoints without extra_state:
            # cross-check best_model.pt and loaded history (never blindly trust last epoch!).
            self.logger.warning(
                "Checkpoint %s lacks extra_state; reconstructing best score/patience from best_model.pt and history.",
                resume_from,
            )
            best_score_cand = self.best_score
            best_epoch_cand = 0
            if self.best_ckpt_path.exists():
                best_ckpt = torch.load(self.best_ckpt_path, map_location="cpu", weights_only=False)
                bm = best_ckpt.get("metrics", {})
                if self.monitor_metric in bm:
                    best_score_cand = float(bm[self.monitor_metric])
                    best_epoch_cand = int(best_ckpt.get("epoch", 0))
            for rec in self.history:
                if self.monitor_metric in rec:
                    val = float(rec[self.monitor_metric])
                    ep = int(rec["epoch"])
                    if best_epoch_cand == 0 or self._is_better_raw(val, best_score_cand):
                        best_score_cand = val
                        best_epoch_cand = ep
            prev_metrics = ckpt.get("metrics", {})
            if best_epoch_cand == 0 and self.monitor_metric in prev_metrics:
                best_score_cand = float(prev_metrics[self.monitor_metric])
                best_epoch_cand = resumed_epoch
            self.best_score = best_score_cand
            self.best_epoch = best_epoch_cand
            self.epochs_without_improvement = max(0, resumed_epoch - self.best_epoch)

        self.logger.info(
            "Resumed %s from %s at epoch %d | history_epochs=%d | best_%s=%.4f (epoch %d) | patience_used=%d/%d",
            self.model_name, resume_from, start_epoch, len(self.history),
            self.monitor_metric, self.best_score, self.best_epoch,
            self.epochs_without_improvement, self.patience,
        )
        return start_epoch

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        resume_from: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """Run full training loop with early stopping, best-checkpointing, and resume support."""
        start_epoch = 1
        if resume_from is not None and Path(resume_from).exists():
            start_epoch = self._restore_resume_state(Path(resume_from))

        self.logger.info(
            "Starting %s training | device=%s | amp=%s (%s) | epochs=%d | params=%s",
            self.model_name, self.device, self.use_amp, self.amp_dtype, self.epochs, count_parameters(self.model),
        )

        if start_epoch > self.epochs:
            self.logger.info(
                "Training already reached target epochs (%d/%d); skipping loop.",
                start_epoch - 1, self.epochs,
            )
        elif self.epochs_without_improvement >= self.patience:
            self.logger.info(
                "Early stopping patience already exhausted (%d/%d); skipping loop.",
                self.epochs_without_improvement, self.patience,
            )
        else:
            for epoch in range(start_epoch, self.epochs + 1):
                t0 = time.time()
                lr_now = float(self.optimizer.param_groups[0]["lr"])
                train_m = self._train_one_epoch(train_loader, epoch)
                val_m = self._validate_one_epoch(val_loader, epoch)

                if self.scheduler is not None:
                    if isinstance(self.scheduler, ReduceLROnPlateau):
                        self.scheduler.step(val_m["val_loss"])
                    else:
                        self.scheduler.step()

                elapsed = time.time() - t0
                record = {
                    "epoch": epoch,
                    "lr": lr_now,
                    "epoch_seconds": round(elapsed, 2),
                    **train_m,
                    **val_m,
                }
                self.history.append(record)

                monitored = float(val_m[self.monitor_metric])
                improved = self._is_improvement(monitored)
                if improved:
                    self.best_score = monitored
                    self.best_epoch = epoch
                    self.epochs_without_improvement = 0
                else:
                    self.epochs_without_improvement += 1

                extra_state = {
                    "best_score": self.best_score,
                    "best_epoch": self.best_epoch,
                    "epochs_without_improvement": self.epochs_without_improvement,
                    "monitor_metric": self.monitor_metric,
                }

                if improved:
                    save_checkpoint(
                        self.best_ckpt_path,
                        self.model,
                        self.optimizer,
                        self.scheduler,
                        epoch,
                        record,
                        self.model_name,
                        self.num_classes,
                        self.class_to_idx,
                        self.config,
                        scaler=self.scaler,
                        extra_state=extra_state,
                    )

                if self.save_last:
                    save_checkpoint(
                        self.last_ckpt_path,
                        self.model,
                        self.optimizer,
                        self.scheduler,
                        epoch,
                        record,
                        self.model_name,
                        self.num_classes,
                        self.class_to_idx,
                        self.config,
                        scaler=self.scaler,
                        extra_state=extra_state,
                    )

                self._save_history()
                self.logger.info(
                    "[%s] Epoch %02d/%02d | lr=%.2e | tr_loss=%.4f tr_acc=%.4f | "
                    "va_loss=%.4f va_acc=%.4f va_mf1=%.4f va_wf1=%.4f | %.1fs%s",
                    self.model_name, epoch, self.epochs, lr_now,
                    train_m["train_loss"], train_m["train_acc"],
                    val_m["val_loss"], val_m["val_acc"],
                    val_m["val_macro_f1"], val_m["val_weighted_f1"],
                    elapsed, " *BEST*" if improved else "",
                )

                if self.epochs_without_improvement >= self.patience:
                    self.logger.info(
                        "Early stopping %s at epoch %d (best %s=%.4f at epoch %d).",
                        self.model_name, epoch, self.monitor_metric, self.best_score, self.best_epoch,
                    )
                    break

        # Aggregate corrupt/skipped files from ALL DataLoader worker PID logs + main process
        corrupt_summary = {}
        for split_lbl, ds in (("train", train_loader.dataset), ("val", val_loader.dataset)):
            records = collect_corrupt_records(
                getattr(ds, "corrupt_log_path", None),
                in_memory_paths=getattr(ds, "corrupt_files", []),
            )
            corrupt_summary[split_lbl] = len(records)
            if records:
                self.logger.warning("%s encountered %d corrupt/skipped images (saved to JSON).", split_lbl, len(records))
                cpath = self.output_dirs["logs"] / f"{self.model_name}_{split_lbl}_corrupt.json"
                cpath.write_text(json.dumps(records, indent=2), encoding="utf-8")

        return {
            "model_name": self.model_name,
            "best_epoch": self.best_epoch,
            "best_score": self.best_score,
            "monitor_metric": self.monitor_metric,
            "best_checkpoint": str(self.best_ckpt_path),
            "best_checkpoint_mb": get_checkpoint_size_mb(self.best_ckpt_path),
            "history_csv": str(self.history_csv_path),
            "corrupt_files_skipped": corrupt_summary,
        }
