"""Phased fine-tuning loop with AMP, cosine LR, early stopping on val macro-F1, checkpoints."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from galaxy_ai.metrics.classification import macro_f1
from galaxy_ai.models.classifier import set_trainable

BEST_CHECKPOINT = "best_model.pth"
LAST_CHECKPOINT = "last_model.pth"
HISTORY_FILE = "history.json"


def class_weights(train_labels: np.ndarray, num_classes: int, power: float) -> torch.Tensor:
    """Weights proportional to ``count ** -power``, rescaled to mean 1."""
    counts = np.bincount(train_labels, minlength=num_classes).astype(np.float64)
    if (counts == 0).any():
        missing = np.flatnonzero(counts == 0).tolist()
        raise ValueError(f"Classes {missing} have no training samples; cannot weight them.")
    inv_counts = counts**-power
    return torch.tensor(inv_counts / inv_counts.mean(), dtype=torch.float32)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    amp: bool,
) -> float:
    """Run one training epoch and return the mean loss."""
    model.train()
    total, count = 0.0, 0
    for images, labels in tqdm(loader, desc="train", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=amp):
            loss = criterion(model(images), labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total += loss.item() * len(labels)
        count += len(labels)
    return total / count


@torch.no_grad()
def predict_with_tta(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp: bool,
    tta_rotations: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (softmax probs, logits, labels), each averaged over ``tta_rotations`` 90° turns."""
    if tta_rotations not in (1, 2, 4):
        raise ValueError(f"tta_rotations must be 1, 2 or 4, got {tta_rotations}")
    model.eval()
    all_probs, all_logits, all_labels = [], [], []
    for images, labels in tqdm(loader, desc="eval", leave=False):
        images = images.to(device, non_blocking=True)
        probs_sum: torch.Tensor | None = None
        logits_sum: torch.Tensor | None = None
        for k in range(tta_rotations):
            view = torch.rot90(images, k=k * (4 // tta_rotations), dims=(2, 3))
            with torch.autocast(device_type=device.type, enabled=amp):
                logits = model(view).float()
            probs = torch.softmax(logits, dim=1)
            probs_sum = probs if probs_sum is None else probs_sum + probs
            logits_sum = logits if logits_sum is None else logits_sum + logits
        all_probs.append((probs_sum / tta_rotations).cpu().numpy())
        all_logits.append((logits_sum / tta_rotations).cpu().numpy())
        all_labels.append(labels.numpy())
    return np.concatenate(all_probs), np.concatenate(all_logits), np.concatenate(all_labels)


def save_checkpoint_atomic(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def train_all_phases(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    cfg: dict[str, Any],
    run_dir: Path,
    device: torch.device,
    max_epochs_override: int | None = None,
) -> dict[str, Any]:
    """Train every phase (each starting from the best weights so far) and return a summary."""
    train_cfg = cfg["training"]
    num_classes = len(cfg["dataset"]["class_names"])
    amp = train_cfg["amp"] and device.type == "cuda"
    run_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, Any]] = []
    best_f1, best_epoch, global_epoch = -1.0, -1, 0

    for phase_idx, phase in enumerate(train_cfg["phases"]):
        if phase_idx > 0:
            best = torch.load(run_dir / BEST_CHECKPOINT, map_location=device, weights_only=True)
            model.load_state_dict(best["model_state"])
        n_trainable = set_trainable(model, phase["unfreeze"], phase.get("last_blocks", 0))
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            params, lr=phase["lr"], weight_decay=train_cfg["weight_decay"]
        )
        max_epochs = max_epochs_override or phase["max_epochs"]
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)
        scaler = torch.amp.GradScaler(device.type, enabled=amp)
        stale = 0
        print(f"== {phase['name']}: {n_trainable:,} trainable params, lr {phase['lr']}")

        for phase_epoch in range(1, max_epochs + 1):
            global_epoch += 1
            start = time.perf_counter()
            lr = optimizer.param_groups[0]["lr"]
            train_loss = train_one_epoch(
                model, train_loader, criterion, optimizer, scaler, device, amp
            )
            scheduler.step()
            probs, logits, labels = predict_with_tta(model, val_loader, device, amp)
            val_loss = float(
                criterion(torch.from_numpy(logits).to(device), torch.from_numpy(labels).to(device))
            )
            val_f1 = macro_f1(labels, probs.argmax(axis=1), num_classes)
            val_acc = float((probs.argmax(axis=1) == labels).mean())
            improved = val_f1 > best_f1
            record = {
                "phase": phase["name"],
                "epoch": global_epoch,
                "phase_epoch": phase_epoch,
                "lr": lr,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_macro_f1": val_f1,
                "val_accuracy": val_acc,
                "improved": improved,
                "seconds": time.perf_counter() - start,
            }
            history.append(record)
            print(
                f"[{phase['name']} {phase_epoch}/{max_epochs}] train_loss {train_loss:.4f} "
                f"val_loss {val_loss:.4f} val_macroF1 {val_f1:.4f} val_acc {val_acc:.4f} "
                f"({record['seconds']:.0f}s){' *' if improved else ''}"
            )

            state = {
                "model_state": model.state_dict(),
                "epoch": global_epoch,
                "phase": phase["name"],
                "val_macro_f1": val_f1,
            }
            if improved:
                best_f1, best_epoch, stale = val_f1, global_epoch, 0
                save_checkpoint_atomic(run_dir / BEST_CHECKPOINT, state)
            else:
                stale += 1
            save_checkpoint_atomic(
                run_dir / LAST_CHECKPOINT,
                {
                    **state,
                    "optimizer_state": optimizer.state_dict(),
                    "scaler_state": scaler.state_dict(),
                },
            )
            (run_dir / HISTORY_FILE).write_text(json.dumps(history, indent=2), encoding="utf-8")
            if stale >= train_cfg["early_stopping_patience"]:
                print(f"Early stopping {phase['name']}: no val macro-F1 gain for {stale} epochs.")
                break

    return {"best_val_macro_f1": best_f1, "best_epoch": best_epoch}
