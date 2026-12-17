"""Segmentation training: AMP, cosine LR, early stopping on val soft Dice, checkpoints."""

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

from galaxy_ai.metrics.segmentation import masked_bce_dice_loss, soft_dice
from galaxy_ai.training.train_loop import (
    BEST_CHECKPOINT,
    HISTORY_FILE,
    LAST_CHECKPOINT,
    save_checkpoint_atomic,
)


@torch.no_grad()
def predict_maps(
    model: nn.Module, loader: DataLoader, device: torch.device, amp: bool, tta_rotations: int = 1
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (probs, targets, known); probs are averaged over ``tta_rotations`` 90° turns."""
    if tta_rotations not in (1, 2, 4):
        raise ValueError(f"tta_rotations must be 1, 2 or 4, got {tta_rotations}")
    model.eval()
    all_probs, all_targets, all_known = [], [], []
    for images, targets, known in tqdm(loader, desc="eval", leave=False):
        images = images.to(device, non_blocking=True)
        total = torch.zeros(images.shape[0], 2, *images.shape[2:], device=device)
        for k in range(tta_rotations):
            turns = k * (4 // tta_rotations)
            with torch.autocast(device_type=device.type, enabled=amp):
                logits = model(torch.rot90(images, k=turns, dims=(2, 3)))
            total += torch.rot90(torch.sigmoid(logits.float()), k=-turns, dims=(2, 3))
        all_probs.append((total / tta_rotations).half().cpu().numpy())
        all_targets.append(targets.half().numpy())
        all_known.append(known.numpy().astype(bool))
    return np.concatenate(all_probs), np.concatenate(all_targets), np.concatenate(all_known)


def train_segmenter(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: dict[str, Any],
    run_dir: Path,
    device: torch.device,
    max_epochs_override: int | None = None,
) -> dict[str, Any]:
    """Train all layers; keep the epoch with the best mean val soft Dice. Returns a summary."""
    train_cfg = cfg["training"]
    amp = train_cfg["amp"] and device.type == "cuda"
    run_dir.mkdir(parents=True, exist_ok=True)
    max_epochs = max_epochs_override or train_cfg["max_epochs"]
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=train_cfg["lr"], weight_decay=train_cfg["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    dice_weight = cfg["loss"]["dice_weight"]
    history: list[dict[str, Any]] = []
    best_score, best_epoch, stale = -1.0, -1, 0

    for epoch in range(1, max_epochs + 1):
        start = time.perf_counter()
        model.train()
        loss_sum, seen = 0.0, 0
        for images, targets, known in tqdm(train_loader, desc="train", leave=False):
            images, targets, known = (
                t.to(device, non_blocking=True) for t in (images, targets, known)
            )
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                logits = model(images)
            loss = masked_bce_dice_loss(logits, targets, known, dice_weight)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.item() * len(images)
            seen += len(images)
        scheduler.step()
        probs, targets_np, known_np = predict_maps(model, val_loader, device, amp)
        per_task = soft_dice(probs, targets_np, known_np)
        score = float(per_task.mean())
        improved = score > best_score
        record = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "train_loss": loss_sum / seen,
            "val_soft_dice_spiral": float(per_task[0]),
            "val_soft_dice_bar": float(per_task[1]),
            "val_soft_dice_mean": score,
            "improved": improved,
            "seconds": time.perf_counter() - start,
        }
        history.append(record)
        print(
            f"[{epoch}/{max_epochs}] train_loss {record['train_loss']:.4f} val soft Dice "
            f"spiral {per_task[0]:.4f} bar {per_task[1]:.4f} ({record['seconds']:.0f}s)"
            f"{' *' if improved else ''}"
        )
        state = {"model_state": model.state_dict(), "epoch": epoch, "val_soft_dice_mean": score}
        if improved:
            best_score, best_epoch, stale = score, epoch, 0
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
            print(f"Early stopping: no val soft Dice gain for {stale} epochs.")
            break

    return {"best_val_soft_dice_mean": best_score, "best_epoch": best_epoch}
