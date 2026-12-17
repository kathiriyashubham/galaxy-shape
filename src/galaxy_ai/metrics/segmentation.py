"""Segmentation loss and scores; only tasks volunteers were asked (``known``) are counted."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch.nn import functional as nnf

EPS = 1e-6


def masked_bce_dice_loss(
    logits: torch.Tensor, target: torch.Tensor, known: torch.Tensor, dice_weight: float
) -> torch.Tensor:
    """BCE on soft targets plus soft Dice, averaged over the (sample, task) pairs that are known."""
    weight = known[:, :, None, None].float()
    n_known = weight.sum().clamp_min(1.0)
    bce = nnf.binary_cross_entropy_with_logits(logits.float(), target, reduction="none")
    bce = (bce * weight).mean(dim=(2, 3)).sum() / n_known
    probs = torch.sigmoid(logits.float())
    inter = (probs * target).sum(dim=(2, 3))
    union = probs.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
    dice = 1.0 - (2.0 * inter + 1.0) / (union + 1.0)
    return bce + dice_weight * (dice * known.float()).sum() / n_known


def soft_dice(probs: np.ndarray, targets: np.ndarray, known: np.ndarray) -> np.ndarray:
    """Dataset-level soft Dice per task between predicted and volunteer-share maps (both 0–1)."""
    scores = []
    for k in range(probs.shape[1]):
        p, t = probs[known[:, k], k].astype(np.float64), targets[known[:, k], k].astype(np.float64)
        scores.append(2 * (p * t).sum() / (p.sum() + t.sum() + EPS))
    return np.array(scores)


def binary_scores(
    probs: np.ndarray,
    targets: np.ndarray,
    known: np.ndarray,
    pred_threshold: float,
    target_threshold: float,
    task: int,
) -> dict[str, float]:
    """Pixel Dice, IoU, precision and recall for one task after thresholding both maps."""
    pred = probs[known[:, task], task] >= pred_threshold
    true = targets[known[:, task], task] >= target_threshold
    tp = float(np.logical_and(pred, true).sum())
    fp = float(np.logical_and(pred, ~true).sum())
    fn = float(np.logical_and(~pred, true).sum())
    return {
        "dice": 2 * tp / (2 * tp + fp + fn + EPS),
        "iou": tp / (tp + fp + fn + EPS),
        "precision": tp / (tp + fp + EPS),
        "recall": tp / (tp + fn + EPS),
    }


def choose_threshold(
    probs: np.ndarray,
    targets: np.ndarray,
    known: np.ndarray,
    target_threshold: float,
    task: int,
    grid: np.ndarray,
) -> float:
    """Prediction threshold from ``grid`` with the best pixel Dice (pick on val only)."""
    dices = [binary_scores(probs, targets, known, t, target_threshold, task)["dice"] for t in grid]
    return float(grid[int(np.argmax(dices))])


def segmentation_report(
    probs: np.ndarray,
    targets: np.ndarray,
    known: np.ndarray,
    thresholds: list[float],
    target_thresholds: list[float],
    task_names: tuple[str, ...],
) -> dict[str, Any]:
    """Soft Dice plus thresholded scores for every task (each with its own target cut-off)."""
    soft = soft_dice(probs, targets, known)
    report: dict[str, Any] = {}
    for k, name in enumerate(task_names):
        report[name] = {
            "galaxies": int(known[:, k].sum()),
            "soft_dice": float(soft[k]),
            "threshold": thresholds[k],
            "target_threshold": target_thresholds[k],
            **binary_scores(probs, targets, known, thresholds[k], target_thresholds[k], k),
        }
    report["mean_soft_dice"] = float(soft.mean())
    report["mean_dice"] = float(np.mean([report[n]["dice"] for n in task_names]))
    return report
