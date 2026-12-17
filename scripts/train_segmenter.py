"""Train the spiral-arm / bar U-Net on Galaxy Zoo: 3D volunteer maps.

Usage (from the project root):
    python scripts/train_segmenter.py --smoke-test
    python scripts/train_segmenter.py --run-name unet_seed42
    python scripts/train_segmenter.py --run-name unet_scratch_seed42 --from-scratch
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from galaxy_ai.config import load_config
from galaxy_ai.data.segmentation import (
    SegmentationDataset,
    build_segment_transform,
    load_segment_index,
)
from galaxy_ai.models.segmenter import build_segmenter
from galaxy_ai.training.segment_loop import train_segmenter
from galaxy_ai.training.train_loop import BEST_CHECKPOINT

SEGMENT_CONFIG = Path("configs/segment.yaml")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(SEGMENT_CONFIG))
    parser.add_argument("--run-name", default=None, help="Output folder under outputs/segment/.")
    parser.add_argument("--seed", type=int, default=None, help="Override the config seed.")
    parser.add_argument(
        "--from-scratch", action="store_true", help="Baseline: no ImageNet weights."
    )
    parser.add_argument(
        "--smoke-test", action="store_true", help="Tiny subset, 1 epoch."
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.from_scratch:
        cfg["model"]["pretrained"] = False
    run_name = args.run_name or ("smoke_test" if args.smoke_test else f"unet_seed{cfg['seed']}")
    run_dir = Path(cfg["paths"]["outputs_dir"]) / run_name
    if (run_dir / BEST_CHECKPOINT).exists() and not args.smoke_test:
        raise FileExistsError(f"{run_dir} already has a trained model; choose another --run-name.")

    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    index = load_segment_index(cfg["paths"]["segment_dir"])
    train_rows, val_rows = index[index["split"] == "train"], index[index["split"] == "val"]
    epochs = None
    if args.smoke_test:
        smoke = cfg["smoke_test"]
        train_rows = train_rows.sample(
            n=min(smoke["train_samples"], len(train_rows)), random_state=cfg["seed"]
        )
        val_rows = val_rows.sample(
            n=min(smoke["val_samples"], len(val_rows)), random_state=cfg["seed"]
        )
        epochs = smoke["epochs"]
    print(f"Device: {device}; train {len(train_rows)} / val {len(val_rows)} galaxies")

    seg_dir, train_cfg = cfg["paths"]["segment_dir"], cfg["training"]
    common = {
        "num_workers": train_cfg["num_workers"],
        "pin_memory": True,
        "persistent_workers": train_cfg["num_workers"] > 0,
    }
    train_loader = DataLoader(
        SegmentationDataset(seg_dir, train_rows, build_segment_transform(cfg, train=True)),
        batch_size=train_cfg["batch_size"],
        shuffle=True,
        drop_last=True,
        generator=torch.Generator().manual_seed(cfg["seed"]),
        **common,
    )
    val_loader = DataLoader(
        SegmentationDataset(seg_dir, val_rows, build_segment_transform(cfg, train=False)),
        batch_size=train_cfg["eval_batch_size"],
        shuffle=False,
        **common,
    )
    model = build_segmenter(cfg).to(device)
    summary = train_segmenter(model, train_loader, val_loader, cfg, run_dir, device, epochs)

    (run_dir / "config_used.yaml").write_text(
        yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8"
    )
    summary.update({"seed": cfg["seed"], "run_name": run_name, "smoke_test": args.smoke_test})
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"Best val soft Dice {summary['best_val_soft_dice_mean']:.4f} "
        f"at epoch {summary['best_epoch']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
