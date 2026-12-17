"""Stratified, duplicate-aware train/val/test splitting."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SPLIT_NAMES = ("train", "val", "test")


def make_splits(
    labels: np.ndarray,
    groups: np.ndarray,
    train: float,
    val: float,
    test: float,
    seed: int,
) -> np.ndarray:
    """Assign each sample to train/val/test, keeping whole duplicate groups together."""
    labels = np.asarray(labels)
    groups = np.asarray(groups)
    if labels.shape != groups.shape:
        raise ValueError(f"labels {labels.shape} and groups {groups.shape} differ in shape")
    if not np.isclose(train + val + test, 1.0):
        raise ValueError(f"split fractions sum to {train + val + test}, expected 1.0")

    frame = pd.DataFrame({"label": labels, "group": groups})
    group_label = frame.groupby("group")["label"].agg(lambda s: s.value_counts().idxmax())
    group_ids = group_label.index.to_numpy()
    strat = group_label.to_numpy()

    train_ids, rest_ids, _, rest_strat = train_test_split(
        group_ids, strat, train_size=train, stratify=strat, random_state=seed
    )
    val_ids, test_ids = train_test_split(
        rest_ids, train_size=val / (val + test), stratify=rest_strat, random_state=seed
    )

    assignment = pd.Series("", index=group_ids, dtype=object)
    assignment.loc[train_ids] = "train"
    assignment.loc[val_ids] = "val"
    assignment.loc[test_ids] = "test"
    return assignment.loc[groups].to_numpy()


def save_splits(meta: pd.DataFrame, split: np.ndarray, splits_dir: str | Path) -> None:
    """Write ``train.csv``, ``val.csv`` and ``test.csv`` (columns: index, label, group)."""
    out = Path(splits_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name in SPLIT_NAMES:
        rows = meta.loc[split == name, ["index", "label", "group"]]
        rows.to_csv(out / f"{name}.csv", index=False)


def load_split(splits_dir: str | Path, name: str) -> pd.DataFrame:
    """Load one split CSV written by :func:`save_splits`."""
    if name not in SPLIT_NAMES:
        raise ValueError(f"Unknown split '{name}'; expected one of {SPLIT_NAMES}")
    path = Path(splits_dir) / f"{name}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run scripts/prepare_galaxy10.py first.")
    return pd.read_csv(path)
