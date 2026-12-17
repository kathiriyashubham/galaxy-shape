"""Classification metrics: macro-F1, per-class precision/recall, confusion matrix, ECE."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int) -> float:
    """Top-1 ECE with ``n_bins`` equal-width confidence bins over (0, 1]."""
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels)
    if probs.ndim != 2 or len(probs) != len(labels):
        raise ValueError(f"probs {probs.shape} must be (N, C) with N == len(labels)={len(labels)}")
    confidence = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.clip(np.digitize(confidence, edges[1:-1], right=True), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = bin_ids == b
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(ece)


def macro_f1(labels: np.ndarray, preds: np.ndarray, num_classes: int) -> float:
    """Macro-averaged F1 over all ``num_classes`` (absent classes count as 0)."""
    return float(
        f1_score(labels, preds, labels=list(range(num_classes)), average="macro", zero_division=0)
    )


def classification_report(
    probs: np.ndarray, labels: np.ndarray, class_names: list[str], ece_bins: int
) -> dict[str, Any]:
    """Full metric set from predicted probabilities (N, C) and integer labels (N,)."""
    n_classes = len(class_names)
    if probs.shape[1] != n_classes:
        raise ValueError(f"probs have {probs.shape[1]} columns, expected {n_classes}")
    preds = probs.argmax(axis=1)
    class_ids = list(range(n_classes))
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, preds, labels=class_ids, zero_division=0
    )
    return {
        "macro_f1": macro_f1(labels, preds, n_classes),
        "accuracy": float(accuracy_score(labels, preds)),
        "ece": expected_calibration_error(probs, labels, ece_bins),
        "per_class": {
            name: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, name in enumerate(class_names)
        },
        "confusion_matrix": confusion_matrix(labels, preds, labels=class_ids).tolist(),
    }


def majority_baseline_probs(train_labels: np.ndarray, n_eval: int, num_classes: int) -> np.ndarray:
    """One-hot probabilities predicting the most common training class for every sample."""
    majority = int(np.bincount(train_labels, minlength=num_classes).argmax())
    probs = np.zeros((n_eval, num_classes), dtype=np.float64)
    probs[:, majority] = 1.0
    return probs


def seed_summary(
    outputs_dir: Path, run_prefix: str, seeds: list[int], split: str
) -> dict[str, dict[str, float]]:
    """Mean and sample std over seeds of macro-F1 and accuracy, without TTA and with TTA4.

    Reads ``outputs_dir/{run_prefix}_seed{seed}/{split}_metrics.json`` for every seed and
    returns e.g. ``{"tta4": {"macro_f1_mean": ..., "macro_f1_std": ..., ...}, "no_tta": ...}``.
    """
    if len(seeds) < 2:
        raise ValueError(f"Need at least 2 seeds for a spread, got {seeds}")
    paths = [Path(outputs_dir) / f"{run_prefix}_seed{s}" / f"{split}_metrics.json" for s in seeds]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing metrics files: {missing}")
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    summary: dict[str, dict[str, float]] = {}
    for mode in ("no_tta", "tta4"):
        summary[mode] = {}
        for metric in ("macro_f1", "accuracy"):
            values = np.array([r[mode][metric] for r in runs], dtype=np.float64)
            summary[mode][f"{metric}_mean"] = float(values.mean())
            summary[mode][f"{metric}_std"] = float(values.std(ddof=1))
    return summary
