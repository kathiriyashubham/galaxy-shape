"""Stratified, duplicate-aware splitting."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from galaxy_ai.data.splits import load_split, make_splits, save_splits


def _labels_with_duplicate_groups(
    n_per_class: int = 200, n_classes: int = 10
) -> tuple[np.ndarray, np.ndarray]:
    labels = np.repeat(np.arange(n_classes), n_per_class)
    groups = np.arange(len(labels))
    groups[1::50] = groups[0::50][: len(groups[1::50])]  # pair some entries as duplicates
    return labels, groups


def test_fractions_and_stratification() -> None:
    labels, groups = _labels_with_duplicate_groups()
    split = make_splits(labels, groups, 0.7, 0.15, 0.15, seed=42)
    for name, frac in (("train", 0.7), ("val", 0.15), ("test", 0.15)):
        assert abs((split == name).mean() - frac) < 0.01
        per_class = np.bincount(labels[split == name], minlength=10) / 200
        assert np.all(np.abs(per_class - frac) < 0.03)


def test_duplicates_stay_together() -> None:
    labels, groups = _labels_with_duplicate_groups()
    split = make_splits(labels, groups, 0.7, 0.15, 0.15, seed=0)
    frame = pd.DataFrame({"group": groups, "split": split})
    assert (frame.groupby("group")["split"].nunique() == 1).all()


def test_deterministic_given_seed() -> None:
    labels, groups = _labels_with_duplicate_groups()
    a = make_splits(labels, groups, 0.7, 0.15, 0.15, seed=42)
    b = make_splits(labels, groups, 0.7, 0.15, 0.15, seed=42)
    c = make_splits(labels, groups, 0.7, 0.15, 0.15, seed=7)
    np.testing.assert_array_equal(a, b)
    assert (a != c).any()


def test_bad_fractions() -> None:
    labels, groups = _labels_with_duplicate_groups()
    with pytest.raises(ValueError, match="sum"):
        make_splits(labels, groups, 0.7, 0.2, 0.2, seed=0)


def test_save_and_load(tmp_path: Path) -> None:
    labels, groups = _labels_with_duplicate_groups()
    meta = pd.DataFrame({"index": np.arange(len(labels)), "label": labels, "group": groups})
    split = make_splits(labels, groups, 0.7, 0.15, 0.15, seed=1)
    save_splits(meta, split, tmp_path)
    parts = [load_split(tmp_path, n) for n in ("train", "val", "test")]
    all_idx = np.concatenate([p["index"].to_numpy() for p in parts])
    assert sorted(all_idx.tolist()) == list(range(len(labels)))
    with pytest.raises(ValueError):
        load_split(tmp_path, "holdout")
