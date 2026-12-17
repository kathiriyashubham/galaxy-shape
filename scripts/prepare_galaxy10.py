"""Validate the Galaxy10 h5, convert it to a .npy memmap, find duplicates, write splits.

Usage (from the project root):
    python scripts/prepare_galaxy10.py [--config configs/classify.yaml]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.neighbors import BallTree

from galaxy_ai.config import DEFAULT_CONFIG, load_config
from galaxy_ai.data.galaxy10 import (
    ARCSEC_PER_RAD,
    conflicting_identical_mask,
    convert_h5_to_memmap,
    describe_h5,
    find_duplicate_groups,
)
from galaxy_ai.data.splits import SPLIT_NAMES, make_splits, save_splits

SEPARATION_THRESHOLDS_ARCSEC = (0.1, 0.5, 1.0, 2.0, 5.0, 10.0)


def nearest_neighbour_arcsec(ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
    """Angular distance from each galaxy to its nearest other entry, in arcsec."""
    coords = np.radians(np.column_stack([dec, ra]))
    dist, _ = BallTree(coords, metric="haversine").query(coords, k=2)
    return dist[:, 1] * ARCSEC_PER_RAD


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    args = parser.parse_args()
    cfg = load_config(args.config)
    ds, paths = cfg["dataset"], cfg["paths"]
    class_names = ds["class_names"]
    h5_path = Path(paths["raw_h5"])
    if not h5_path.is_file():
        raise FileNotFoundError(f"{h5_path} not found; run scripts/download_galaxy10.py first.")

    contents = describe_h5(h5_path)
    print("h5 keys: " + ", ".join(f"{k} {tuple(v['shape'])}" for k, v in contents.items()))
    meta = convert_h5_to_memmap(
        h5_path,
        paths["processed_dir"],
        len(class_names),
        ds["image_size"],
        ds["num_channels"],
        ds["conversion_chunk_size"],
    )

    nn_sep = nearest_neighbour_arcsec(meta["ra"].to_numpy(), meta["dec"].to_numpy())
    meta["group"] = find_duplicate_groups(
        meta["ra"].to_numpy(), meta["dec"].to_numpy(), ds["duplicate_radius_arcsec"]
    )
    group_sizes = meta.groupby("group")["index"].transform("size")
    dup_groups = meta[group_sizes > 1].groupby("group")
    conflicting = int((dup_groups["label"].nunique() > 1).sum())

    meta["conflicting_identical"] = conflicting_identical_mask(
        meta["pixel_hash"].to_numpy(), meta["label"].to_numpy()
    )
    keep = np.ones(len(meta), dtype=bool)
    if ds["drop_conflicting_identical"]:
        keep &= ~meta["conflicting_identical"].to_numpy()
    split = np.full(len(meta), "dropped", dtype=object)
    split[keep] = make_splits(
        meta.loc[keep, "label"].to_numpy(),
        meta.loc[keep, "group"].to_numpy(),
        cfg["split"]["train"],
        cfg["split"]["val"],
        cfg["split"]["test"],
        cfg["seed"],
    )
    save_splits(meta, split, paths["splits_dir"])
    meta.to_csv(Path(paths["processed_dir"]) / "metadata.csv", index=False)

    counts = np.bincount(meta["label"], minlength=len(class_names))
    report = {
        "n_images": len(meta),
        "class_counts": {name: int(c) for name, c in zip(class_names, counts, strict=True)},
        "imbalance_ratio_max_over_min": float(counts.max() / counts.min()),
        "blank_images": meta.loc[meta["blank"], "index"].tolist(),
        "low_variance_images_std_lt_1": meta.loc[meta["pixel_std"] < 1.0, "index"].tolist(),
        "redshift_nan": int(meta["redshift"].isna().sum()),
        "pxscale_values": sorted(meta["pxscale"].round(4).unique().tolist()),
        "nearest_neighbour_pairs_within_arcsec": {
            str(t): int((nn_sep < t).sum()) for t in SEPARATION_THRESHOLDS_ARCSEC
        },
        "duplicate_radius_arcsec": ds["duplicate_radius_arcsec"],
        "duplicate_groups": int(dup_groups.ngroups),
        "images_in_duplicate_groups": int((group_sizes > 1).sum()),
        "duplicate_groups_with_conflicting_labels": conflicting,
        "pixel_identical_conflicting_label_images": int(meta["conflicting_identical"].sum()),
        "dropped_images": meta.loc[~keep, "index"].tolist(),
        "split_sizes": {name: int((split == name).sum()) for name in SPLIT_NAMES},
        "split_class_counts": {
            name: np.bincount(meta.loc[split == name, "label"], minlength=len(class_names)).tolist()
            for name in SPLIT_NAMES
        },
    }
    report_path = Path(paths["processed_dir"]) / "validation_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"{report['n_images']} images, {len(report['dropped_images'])} dropped, "
        f"splits {report['split_sizes']}; details in {report_path}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
