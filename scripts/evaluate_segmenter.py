"""Score a trained U-Net (or the mean-map baseline) against the volunteer maps.

Val picks the prediction threshold per task; test reuses it and runs once per run.

Usage (from the project root):
    python scripts/evaluate_segmenter.py --run-dir outputs/segment/unet_seed42 --split val
    python scripts/evaluate_segmenter.py --mean-map-baseline --split val
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from galaxy_ai.config import load_config
from galaxy_ai.data.gz3d import TASKS
from galaxy_ai.data.segmentation import (
    IMAGES_FILE,
    TARGETS_FILE,
    SegmentationDataset,
    build_segment_transform,
    load_segment_index,
)
from galaxy_ai.metrics.segmentation import choose_threshold, segmentation_report
from galaxy_ai.models.segmenter import build_segmenter
from galaxy_ai.training.segment_loop import predict_maps
from galaxy_ai.training.train_loop import BEST_CHECKPOINT

SEGMENT_CONFIG = Path("configs/segment.yaml")
THRESHOLD_GRID = np.round(np.arange(0.05, 0.96, 0.05), 2)
TTA_ROTATIONS = 4


def mean_map_probs(cfg: dict, rows, train_rows) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Baseline: every galaxy gets the average training map of each task."""
    seg_dir = Path(cfg["paths"]["segment_dir"])
    targets = np.load(seg_dir / TARGETS_FILE, mmap_mode="r")
    mean = np.zeros(targets.shape[1:], dtype=np.float32)
    for k, col in enumerate(("spiral_known", "bar_known")):
        picked = train_rows.loc[train_rows[col], "row"].to_numpy()
        mean[k] = targets[picked, k].astype(np.float32).mean(axis=0) / 255.0
    eval_targets = targets[rows["row"].to_numpy()].astype(np.float32) / 255.0
    probs = np.broadcast_to(mean, eval_targets.shape).astype(np.float16)
    known = rows[["spiral_known", "bar_known"]].to_numpy(dtype=bool)
    return probs, eval_targets.astype(np.float16), known


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(SEGMENT_CONFIG))
    parser.add_argument("--split", choices=("val", "test"), required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--run-dir", type=Path)
    group.add_argument("--mean-map-baseline", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    index = load_segment_index(cfg["paths"]["segment_dir"])
    rows = index[index["split"] == args.split]
    out_dir = (
        Path(cfg["paths"]["outputs_dir"]) / "mean_map_baseline"
        if args.mean_map_baseline
        else args.run_dir.resolve()
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / f"{args.split}_metrics.json"
    thresholds_path = out_dir / "thresholds.json"
    if args.split == "test" and metrics_path.exists():
        raise FileExistsError(f"{metrics_path} exists: the test set is evaluated once per run.")
    if args.split == "test" and not thresholds_path.is_file():
        raise FileNotFoundError(f"{thresholds_path} missing; evaluate on val first.")

    results: dict[str, dict] = {}
    if args.mean_map_baseline:
        runs = {"mean_map": mean_map_probs(cfg, rows, index[index["split"] == "train"])}
    else:
        if not (out_dir / BEST_CHECKPOINT).is_file():
            raise FileNotFoundError(
                f"{out_dir / BEST_CHECKPOINT} not found; train the model first."
            )
        for name in (IMAGES_FILE, TARGETS_FILE):
            if not (Path(cfg["paths"]["segment_dir"]) / name).is_file():
                raise FileNotFoundError(f"{name} missing; run prepare_segmentation.py.")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = build_segmenter(cfg, pretrained=False).to(device)
        state = torch.load(out_dir / BEST_CHECKPOINT, map_location=device, weights_only=True)
        model.load_state_dict(state["model_state"])
        loader = DataLoader(
            SegmentationDataset(
                cfg["paths"]["segment_dir"], rows, build_segment_transform(cfg, train=False)
            ),
            batch_size=cfg["training"]["eval_batch_size"],
        )
        amp = cfg["training"]["amp"] and device.type == "cuda"
        runs = {
            "no_tta": predict_maps(model, loader, device, amp, 1),
            f"tta{TTA_ROTATIONS}": predict_maps(model, loader, device, amp, TTA_ROTATIONS),
        }

    target_thr = list(cfg["target_thresholds"])
    chosen = json.loads(thresholds_path.read_text()) if args.split == "test" else {}
    for name, (probs, targets, known) in runs.items():
        if args.split == "val":
            chosen[name] = [
                choose_threshold(probs, targets, known, target_thr[k], k, THRESHOLD_GRID)
                for k in range(len(TASKS))
            ]
        results[name] = segmentation_report(probs, targets, known, chosen[name], target_thr, TASKS)
        r = results[name]
        print(
            f"[{args.split} / {name}] mean Dice {r['mean_dice']:.4f}  "
            f"mean soft Dice {r['mean_soft_dice']:.4f}"
        )
        for task in TASKS:
            t = r[task]
            print(
                f"    {task:6s} Dice {t['dice']:.3f}  IoU {t['iou']:.3f}  P {t['precision']:.3f}  "
                f"R {t['recall']:.3f}  soft Dice {t['soft_dice']:.3f}  thr {t['threshold']}  "
                f"n={t['galaxies']}"
            )
    if args.split == "val":
        thresholds_path.write_text(json.dumps(chosen, indent=2), encoding="utf-8")
    metrics_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved metrics to {metrics_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
