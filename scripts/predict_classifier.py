"""CPU inference: print the top-k galaxy classes for one or more image files.

Uses only the export package (best_model.pth, classes.json, config.json).

Usage (from the project root):
    python scripts/predict_classifier.py --package outputs/effnet_full_seed42/export galaxy.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from galaxy_ai.export import load_package, predict_top_k, preprocess_for_inference


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--package", type=Path, required=True, help="Export package directory.")
    parser.add_argument("images", type=Path, nargs="+", help="Image files (any PIL format).")
    args = parser.parse_args()

    torch.set_grad_enabled(False)
    model, classes, config = load_package(args.package, device="cpu")
    for path in args.images:
        if not path.is_file():
            raise FileNotFoundError(f"Image not found: {path}")
        with Image.open(path) as img:
            array = np.asarray(img.convert("RGB"), dtype=np.uint8)
        probs, idx = predict_top_k(model, preprocess_for_inference(array, config), config)
        print(f"{path}  (input {array.shape[1]}x{array.shape[0]})")
        for rank, (p, i) in enumerate(zip(probs[0], idx[0], strict=True), start=1):
            print(f"  {rank}. {classes[i]:26s} {p:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
