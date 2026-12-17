"""Evaluate an exported classifier (or the majority-class baseline) on the val or test split.

Usage (from the project root):
    python scripts/evaluate_classifier.py --run-dir outputs/effnet_full_seed42 --split val
    python scripts/evaluate_classifier.py --majority-baseline --split val
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from galaxy_ai.config import DEFAULT_CONFIG, load_config
from galaxy_ai.data.galaxy10 import IMAGES_FILE, Galaxy10Dataset
from galaxy_ai.data.splits import load_split
from galaxy_ai.data.transforms import build_eval_transform
from galaxy_ai.data.unseen import CUTOUT_MANIFEST, load_cutout_manifest
from galaxy_ai.export import load_package
from galaxy_ai.metrics.classification import classification_report, majority_baseline_probs
from galaxy_ai.training.train_loop import predict_with_tta


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--split", choices=("val", "test"), required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--run-dir", type=Path, help="Training run folder containing export/.")
    group.add_argument("--majority-baseline", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    class_names = cfg["dataset"]["class_names"]
    splits_dir = cfg["paths"]["splits_dir"]
    eval_df = load_split(splits_dir, args.split)
    labels = eval_df["label"].to_numpy()
    ece_bins = cfg["evaluation"]["ece_bins"]

    if args.majority_baseline:
        out_dir = Path(cfg["paths"]["outputs_dir"]) / "majority_baseline"
    else:
        out_dir = args.run_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / f"{args.split}_metrics.json"
    if args.split == "test" and metrics_path.exists():
        raise FileExistsError(
            f"{metrics_path} exists: the test set has already been evaluated for this run. "
            "It is evaluated once by design; delete the file yourself only if that is intended."
        )

    results: dict[str, dict] = {}
    if args.majority_baseline:
        train_labels = load_split(splits_dir, "train")["label"].to_numpy()
        probs = majority_baseline_probs(train_labels, len(labels), len(class_names))
        results["majority"] = classification_report(probs, labels, class_names, ece_bins)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, classes, _ = load_package(out_dir / "export", device)
        if classes != class_names:
            raise ValueError("Export classes.json does not match the config class order.")
        dataset = Galaxy10Dataset(
            Path(cfg["paths"]["processed_dir"]) / IMAGES_FILE,
            eval_df["index"].to_numpy(),
            labels,
            build_eval_transform(cfg),
        )
        loader = DataLoader(
            dataset,
            batch_size=cfg["training"]["eval_batch_size"],
            num_workers=cfg["training"]["num_workers"],
            pin_memory=True,
        )
        amp = cfg["training"]["amp"] and device.type == "cuda"
        rotations = cfg["evaluation"]["tta_rotations"]
        pred_rows = {"index": eval_df["index"], "label": labels}
        for name, n_rot in (("no_tta", 1), (f"tta{rotations}", rotations)):
            probs, _, _ = predict_with_tta(model, loader, device, amp, n_rot)
            results[name] = classification_report(probs, labels, class_names, ece_bins)
            pred_rows[f"pred_{name}"] = probs.argmax(axis=1)
            pred_rows[f"conf_{name}"] = probs.max(axis=1)
        pd.DataFrame(pred_rows).to_csv(out_dir / f"{args.split}_predictions.csv", index=False)

        # On val, also score downloaded cutouts of val galaxies (catches image-source shortcuts).
        val_cutouts = Path(cfg["paths"]["unseen_dir"]) / "val_control"
        if args.split == "val" and (val_cutouts / CUTOUT_MANIFEST).is_file():
            cut_df = load_cutout_manifest(val_cutouts)
            cut_loader = DataLoader(
                Galaxy10Dataset(
                    val_cutouts / IMAGES_FILE,
                    np.arange(len(cut_df)),
                    cut_df["label"].to_numpy(),
                    build_eval_transform(cfg),
                ),
                batch_size=cfg["training"]["eval_batch_size"],
            )
            for name, n_rot in (("no_tta", 1), (f"tta{rotations}", rotations)):
                probs, _, cut_labels = predict_with_tta(model, cut_loader, device, amp, n_rot)
                results[f"cutouts_{name}"] = classification_report(
                    probs, cut_labels, class_names, ece_bins
                )

    metrics_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    for name, r in results.items():
        print(f"[{args.split} / {name}] macro-F1 {r['macro_f1']:.4f}  accuracy {r['accuracy']:.4f}")
    print(f"Saved metrics to {metrics_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
