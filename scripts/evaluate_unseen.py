"""Evaluate an exported classifier once on the unseen galaxies and the control set.

Usage (from the project root):
    python scripts/evaluate_unseen.py --run-dir outputs/effnet_full_seed42
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from galaxy_ai.config import DEFAULT_CONFIG, load_config
from galaxy_ai.data.galaxy10 import IMAGES_FILE, Galaxy10Dataset
from galaxy_ai.data.transforms import build_eval_transform
from galaxy_ai.data.unseen import load_cutout_manifest
from galaxy_ai.export import load_package
from galaxy_ai.metrics.classification import classification_report
from galaxy_ai.training.train_loop import predict_with_tta

METRICS_FILE = "unseen_metrics.json"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    class_names = cfg["dataset"]["class_names"]
    run_dir = args.run_dir.resolve()
    metrics_path = run_dir / METRICS_FILE
    if metrics_path.exists():
        raise FileExistsError(
            f"{metrics_path} exists: the unseen set has already been evaluated for this run."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, classes, _ = load_package(run_dir / "export", device)
    if classes != class_names:
        raise ValueError("Export classes.json does not match the config class order.")
    amp = cfg["training"]["amp"] and device.type == "cuda"
    rotations = cfg["evaluation"]["tta_rotations"]
    transform = build_eval_transform(cfg)
    out_dir = Path(cfg["paths"]["unseen_dir"])
    control = load_cutout_manifest(out_dir / "control")
    unseen = load_cutout_manifest(out_dir / "unseen")
    sets = {
        "control_galaxy10_images": (
            Path(cfg["paths"]["processed_dir"]) / IMAGES_FILE,
            control["index"].to_numpy(),
            control,
        ),
        "control_cutouts": (out_dir / "control" / IMAGES_FILE, np.arange(len(control)), control),
        "unseen_cutouts": (out_dir / "unseen" / IMAGES_FILE, np.arange(len(unseen)), unseen),
    }

    results: dict[str, dict] = {}
    for set_name, (images_path, indices, manifest) in sets.items():
        labels = manifest["label"].to_numpy()
        loader = DataLoader(
            Galaxy10Dataset(images_path, indices, labels, transform),
            batch_size=cfg["training"]["eval_batch_size"],
        )
        for tta, n_rot in (("no_tta", 1), (f"tta{rotations}", rotations)):
            probs, _, _ = predict_with_tta(model, loader, device, amp, n_rot)
            report = classification_report(
                probs, labels, class_names, cfg["evaluation"]["ece_bins"]
            )
            results[f"{set_name}/{tta}"] = report
            print(
                f"[{set_name} / {tta}] n={len(labels)} macro-F1 {report['macro_f1']:.4f}  "
                f"accuracy {report['accuracy']:.4f}"
            )
    metrics_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved metrics to {metrics_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
