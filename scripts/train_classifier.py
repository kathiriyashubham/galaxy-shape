"""Train the Galaxy10 classifier and export the best model.

Usage (from the project root):
    python scripts/train_classifier.py --smoke-test
    python scripts/train_classifier.py --run-name effnet_full_seed42 --full-finetune
    python scripts/train_classifier.py --run-name effnet_seed42
    python scripts/train_classifier.py --run-name scratch_seed42 --from-scratch
    python scripts/train_classifier.py --run-name norot_full_seed42 --full-finetune \
        --no-rotation-aug
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

from galaxy_ai.config import DEFAULT_CONFIG, load_config
from galaxy_ai.data.galaxy10 import IMAGES_FILE, Galaxy10Dataset
from galaxy_ai.data.splits import load_split
from galaxy_ai.data.transforms import build_eval_transform, build_train_transform
from galaxy_ai.export import export_package
from galaxy_ai.models.classifier import build_classifier
from galaxy_ai.training.train_loop import BEST_CHECKPOINT, class_weights, train_all_phases


def seed_all_rngs(seed: int) -> None:
    """Seed Python, NumPy and PyTorch RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_galaxy_loaders(
    cfg: dict[str, Any], train_df: pd.DataFrame, val_df: pd.DataFrame, batch_size: int
) -> tuple[DataLoader, DataLoader]:
    """Build train/val DataLoaders over the Galaxy10 memmap."""
    train_cfg = cfg["training"]
    images = Path(cfg["paths"]["processed_dir"]) / IMAGES_FILE
    train_ds = Galaxy10Dataset(
        images,
        train_df["index"].to_numpy(),
        train_df["label"].to_numpy(),
        build_train_transform(cfg),
    )
    val_ds = Galaxy10Dataset(
        images, val_df["index"].to_numpy(), val_df["label"].to_numpy(), build_eval_transform(cfg)
    )
    common = {
        "num_workers": train_cfg["num_workers"],
        "pin_memory": True,
        "persistent_workers": train_cfg["num_workers"] > 0,
    }
    generator = torch.Generator().manual_seed(cfg["seed"])
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, drop_last=True, generator=generator, **common
    )
    val_loader = DataLoader(
        val_ds, batch_size=train_cfg["eval_batch_size"], shuffle=False, **common
    )
    return train_loader, val_loader


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--run-name", default=None, help="Output folder under outputs/.")
    parser.add_argument("--seed", type=int, default=None, help="Override the config seed.")
    parser.add_argument(
        "--from-scratch", action="store_true", help="Baseline: no ImageNet weights."
    )
    parser.add_argument(
        "--full-finetune",
        action="store_true",
        help="Train all layers from epoch 1 (training.full_phases) instead of the phased schedule.",
    )
    parser.add_argument("--no-rotation-aug", action="store_true", help="Baseline: no rotation aug.")
    parser.add_argument("--smoke-test", action="store_true", help="Tiny subset, 1 epoch per phase.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.from_scratch:
        cfg["model"]["pretrained"] = False
    if args.from_scratch or args.full_finetune:
        cfg["training"]["phases"] = cfg["training"]["full_phases"]
    if args.no_rotation_aug:
        cfg["augment"]["rotation"] = False
    run_name = args.run_name or ("smoke_test" if args.smoke_test else f"run_seed{cfg['seed']}")
    run_dir = Path(cfg["paths"]["outputs_dir"]) / run_name
    if (run_dir / BEST_CHECKPOINT).exists() and not args.smoke_test:
        raise FileExistsError(f"{run_dir} already has a trained model; choose another --run-name.")
    run_dir.mkdir(parents=True, exist_ok=True)

    seed_all_rngs(cfg["seed"])
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    splits_dir = cfg["paths"]["splits_dir"]
    train_df, val_df = load_split(splits_dir, "train"), load_split(splits_dir, "val")
    weight_labels = train_df["label"].to_numpy()
    epochs_override = None
    if args.smoke_test:
        smoke_cfg = cfg["smoke_test"]
        train_df = train_df.sample(n=smoke_cfg["train_samples"], random_state=cfg["seed"])
        val_df = val_df.sample(n=smoke_cfg["val_samples"], random_state=cfg["seed"])
        epochs_override = smoke_cfg["epochs_per_phase"]
    print(f"Training on {device}: {len(train_df)} train / {len(val_df)} val images")

    num_classes = len(cfg["dataset"]["class_names"])
    weights = class_weights(weight_labels, num_classes, cfg["loss"]["class_weight_power"])
    criterion = nn.CrossEntropyLoss(
        weight=weights.to(device), label_smoothing=cfg["loss"]["label_smoothing"]
    )

    used_cfg = copy.deepcopy(cfg)
    for batch_size in (cfg["training"]["batch_size"], cfg["training"]["fallback_batch_size"]):
        try:
            model = build_classifier(cfg).to(device)
            train_loader, val_loader = build_galaxy_loaders(cfg, train_df, val_df, batch_size)
            summary = train_all_phases(
                model, train_loader, val_loader, criterion, cfg, run_dir, device, epochs_override
            )
            used_cfg["training"]["batch_size_used"] = batch_size
            break
        except torch.OutOfMemoryError:
            if batch_size == cfg["training"]["fallback_batch_size"]:
                raise
            print(f"Out of GPU memory at batch {batch_size}; retrying with the fallback size.")
            del model
            torch.cuda.empty_cache()

    used_cfg["class_weights"] = weights.tolist()
    (run_dir / "config_used.yaml").write_text(
        yaml.safe_dump(used_cfg, sort_keys=False), encoding="utf-8"
    )
    best = torch.load(run_dir / BEST_CHECKPOINT, map_location="cpu", weights_only=True)
    export_dir = export_package(best["model_state"], cfg, run_dir / "export")
    summary.update(
        {
            "seed": cfg["seed"],
            "run_name": run_name,
            "smoke_test": args.smoke_test,
            "best_phase": best["phase"],
        }
    )
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"Best val macro-F1 {summary['best_val_macro_f1']:.4f} at epoch {summary['best_epoch']} "
        f"({best['phase']}); model exported to {export_dir}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
