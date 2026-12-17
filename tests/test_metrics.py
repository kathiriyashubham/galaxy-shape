"""Metrics and class weighting."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from galaxy_ai.analysis import axis_ratio
from galaxy_ai.metrics.classification import (
    classification_report,
    expected_calibration_error,
    macro_f1,
    majority_baseline_probs,
    seed_summary,
)
from galaxy_ai.training.train_loop import class_weights


def test_ece_zero_when_calibrated() -> None:
    probs = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert expected_calibration_error(probs, np.array([0, 1]), n_bins=10) == 0.0


def test_ece_known_value() -> None:
    # Four predictions at confidence 0.8, half correct: |0.5 - 0.8| = 0.3.
    probs = np.array([[0.8, 0.2]] * 4)
    labels = np.array([0, 0, 1, 1])
    assert expected_calibration_error(probs, labels, n_bins=10) == pytest.approx(0.3)


def test_macro_f1_counts_missing_classes() -> None:
    labels = np.array([0, 0, 1, 1])
    preds = np.array([0, 0, 1, 1])
    assert macro_f1(labels, preds, num_classes=2) == 1.0
    assert macro_f1(labels, preds, num_classes=4) == 0.5


def test_classification_report_and_majority() -> None:
    names = ["a", "b", "c"]
    train = np.array([0, 1, 1, 1, 2])
    labels = np.array([1, 1, 0, 2])
    probs = majority_baseline_probs(train, len(labels), 3)
    report = classification_report(probs, labels, names, ece_bins=10)
    assert report["accuracy"] == 0.5
    assert report["per_class"]["b"]["recall"] == 1.0
    assert report["per_class"]["a"]["recall"] == 0.0
    assert report["confusion_matrix"] == [[0, 1, 0], [0, 2, 0], [0, 1, 0]]
    assert report["macro_f1"] == pytest.approx((2 * 0.5 * 1 / 1.5) / 3)


def test_axis_ratio_of_an_ellipse() -> None:
    y, x = np.mgrid[:128, :128] - 63.5
    ellipse = np.exp(-((x / 20.0) ** 2 + (y / 10.0) ** 2))
    image = np.repeat((ellipse * 255)[:, :, None], 3, axis=2)
    assert axis_ratio(image) == pytest.approx(0.5, abs=0.05)
    with pytest.raises(ValueError, match="No galaxy light"):
        axis_ratio(np.zeros((128, 128)))


def test_class_weights_inverse_sqrt() -> None:
    w = class_weights(np.array([0] * 100 + [1] * 25), num_classes=2, power=0.5)
    assert w.mean().item() == pytest.approx(1.0)
    assert (w[1] / w[0]).item() == pytest.approx(2.0)
    with pytest.raises(ValueError, match="no training samples"):
        class_weights(np.array([0, 0]), num_classes=2, power=0.5)


def test_seed_summary_mean_and_std(tmp_path: Path) -> None:
    for seed, f1 in [(1, 0.80), (2, 0.84), (3, 0.88)]:
        run = tmp_path / f"net_seed{seed}"
        run.mkdir()
        scores = {"macro_f1": f1, "accuracy": 0.9}
        (run / "val_metrics.json").write_text(json.dumps({"no_tta": scores, "tta4": scores}))
    summary = seed_summary(tmp_path, "net", [1, 2, 3], "val")
    assert summary["tta4"]["macro_f1_mean"] == pytest.approx(0.84)
    assert summary["tta4"]["macro_f1_std"] == pytest.approx(0.04)
    assert summary["no_tta"]["accuracy_std"] == pytest.approx(0.0)
    with pytest.raises(FileNotFoundError, match="net_seed4"):
        seed_summary(tmp_path, "net", [1, 4], "val")
    with pytest.raises(ValueError, match="at least 2 seeds"):
        seed_summary(tmp_path, "net", [1], "val")
