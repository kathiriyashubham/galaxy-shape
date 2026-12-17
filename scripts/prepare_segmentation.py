"""Build the segmentation set: DESI images + spiral/bar volunteer-share maps, and the splits.

Usage (from the project root):
    python scripts/prepare_segmentation.py [--config configs/segment.yaml]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from galaxy_ai.config import load_config
from galaxy_ai.data.galaxy10 import find_duplicate_groups
from galaxy_ai.data.gz3d import MASKS_SUBDIR, TASKS, mask_file_name, read_vote_maps
from galaxy_ai.data.segmentation import IMAGES_FILE, INDEX_FILE, KNOWN_COLUMNS, TARGETS_FILE
from galaxy_ai.data.splits import SPLIT_NAMES, make_splits
from galaxy_ai.data.unseen import CUTOUT_MANIFEST, decode_cutout

SEGMENT_CONFIG = Path("configs/segment.yaml")
DUPLICATE_RADIUS_ARCSEC = 35.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(SEGMENT_CONFIG))
    args = parser.parse_args()
    cfg = load_config(args.config)
    seg_dir = Path(cfg["paths"]["segment_dir"])
    masks_dir = Path(cfg["paths"]["gz3d_dir"]) / MASKS_SUBDIR
    size = cfg["images"]["image_size"]

    manifest_path = seg_dir / CUTOUT_MANIFEST
    if not manifest_path.is_file():
        raise FileNotFoundError(f"{manifest_path} not found; run fetch_segment_images.py first.")
    manifest = pd.read_csv(manifest_path)
    galaxies = manifest[manifest["status"] == "ok"].reset_index(drop=True)

    images = np.lib.format.open_memmap(
        seg_dir / IMAGES_FILE, mode="w+", dtype=np.uint8, shape=(len(galaxies), size, size, 3)
    )
    targets = np.lib.format.open_memmap(
        seg_dir / TARGETS_FILE, mode="w+", dtype=np.uint8, shape=(len(galaxies), 2, size, size)
    )
    known = np.zeros((len(galaxies), 2), dtype=bool)
    for row, g in enumerate(tqdm(galaxies.itertuples(), total=len(galaxies), desc="building")):
        images[row] = decode_cutout((seg_dir / "images" / f"{g.manga_id}.jpg").read_bytes(), size)
        maps, known[row] = read_vote_maps(masks_dir / mask_file_name(g.mask_file), size)
        targets[row] = np.round(maps * 255).astype(np.uint8)
    images.flush()
    targets.flush()

    # Stratify on which tasks were asked; keep galaxies closer than 35" in one split.
    strata = known[:, 0].astype(int) + 2 * known[:, 1].astype(int)
    groups = find_duplicate_groups(
        galaxies["ra"].to_numpy(), galaxies["dec"].to_numpy(), DUPLICATE_RADIUS_ARCSEC
    )
    split = make_splits(
        strata,
        groups,
        cfg["split"]["train"],
        cfg["split"]["val"],
        cfg["split"]["test"],
        cfg["seed"],
    )
    index = pd.DataFrame(
        {
            "row": np.arange(len(galaxies)),
            "manga_id": galaxies["manga_id"],
            "ra": galaxies["ra"],
            "dec": galaxies["dec"],
            KNOWN_COLUMNS[0]: known[:, 0],
            KNOWN_COLUMNS[1]: known[:, 1],
            "split": split,
        }
    )
    index.to_csv(seg_dir / INDEX_FILE, index=False)

    report = {"galaxies": len(index), "split_sizes": index["split"].value_counts().to_dict()}
    for k, task in enumerate(TASKS):
        thr = round(cfg["target_thresholds"][k] * 255)
        asked = known[:, k]
        best_share = targets[asked, k].reshape(int(asked.sum()), -1).max(axis=1) / 255
        report[f"{task}_asked"] = int(asked.sum())
        report[f"{task}_median_best_pixel_share"] = float(np.median(best_share))
        report[f"{task}_pixel_share_above_threshold"] = float((targets[asked, k] >= thr).mean())
        report[f"{task}_galaxies_with_any_marked_pixel"] = int(
            (targets[asked, k].reshape(int(asked.sum()), -1) >= thr).any(axis=1).sum()
        )
    report["split_by_task"] = {
        s: {
            t: int(index.loc[index["split"] == s, KNOWN_COLUMNS[k]].sum())
            for k, t in enumerate(TASKS)
        }
        for s in SPLIT_NAMES
    }
    report_path = seg_dir / "prepare_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    sizes = report["split_sizes"]
    print(f"{report['galaxies']} galaxies, splits {sizes}; details in {report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
