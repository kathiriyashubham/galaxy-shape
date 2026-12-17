"""Write the documented failure case: the most confident test mistakes for one class pair.

Usage (from the project root):
    python scripts/analyse_failure_case.py --run-dir outputs/effnet_full_seed42
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from galaxy_ai.analysis import axis_ratio
from galaxy_ai.config import DEFAULT_CONFIG, load_config
from galaxy_ai.data.galaxy10 import IMAGES_FILE
from galaxy_ai.data.splits import load_split


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    fc = cfg["failure_case"]
    names = cfg["dataset"]["class_names"]
    tta = f"tta{cfg['evaluation']['tta_rotations']}"
    true_k, pred_k = names.index(fc["true_class"]), names.index(fc["predicted_class"])
    run_dir = args.run_dir.resolve()
    images = np.load(Path(cfg["paths"]["processed_dir"]) / IMAGES_FILE, mmap_mode="r")

    preds = pd.read_csv(run_dir / "test_predictions.csv")
    wrong = preds[(preds["label"] == true_k) & (preds[f"pred_{tta}"] == pred_k)]
    wrong = wrong.sort_values(f"conf_{tta}", ascending=False).head(fc["examples"])
    if wrong.empty:
        raise ValueError(
            f"No test galaxies of '{fc['true_class']}' predicted as '{fc['predicted_class']}'"
        )

    train = load_split(cfg["paths"]["splits_dir"], "train")
    rng = np.random.default_rng(cfg["seed"])
    ratios = {}
    for k in (true_k, pred_k):
        idx = train.loc[train["label"] == k, "index"].to_numpy()
        idx = rng.choice(idx, min(fc["train_sample_per_class"], len(idx)), replace=False)
        ratios[k] = np.array([axis_ratio(images[int(i)]) for i in idx])
    pred_q75 = np.percentile(ratios[pred_k], 75)

    test_report = json.loads((run_dir / "test_metrics.json").read_text())[tta]
    matrix = np.asarray(test_report["confusion_matrix"])
    weights = yaml.safe_load((run_dir / "config_used.yaml").read_text())["class_weights"]
    result = {
        "split": "test",
        "model": f"{run_dir.name} ({tta.upper()})",
        "summary": f"{fc['true_class']} predicted as {fc['predicted_class']}",
        "examples": [
            {
                "index": int(r["index"]),
                "true": fc["true_class"],
                "pred": fc["predicted_class"],
                "confidence": round(float(r[f"conf_{tta}"]), 3),
                "axis_ratio_b_over_a": round(axis_ratio(images[int(r["index"])]), 2),
            }
            for _, r in wrong.iterrows()
        ],
        "evidence": {
            "train_axis_ratio_IQR_true_class": np.round(
                np.percentile(ratios[true_k], [25, 75]), 2
            ).tolist(),
            "train_axis_ratio_IQR_predicted_class": np.round(
                np.percentile(ratios[pred_k], [25, 75]), 2
            ).tolist(),
            "train_true_class_with_predicted_like_axis_ratio_frac": round(
                float((ratios[true_k] <= pred_q75).mean()), 3
            ),
            "class_weight_true_class": round(weights[true_k], 3),
            "class_weight_predicted_class": round(weights[pred_k], 3),
            "test_predicted_class_precision": round(
                test_report["per_class"][fc["predicted_class"]]["precision"], 3
            ),
            "test_predicted_class_recall": round(
                test_report["per_class"][fc["predicted_class"]]["recall"], 3
            ),
            "test_predicted_as_predicted_class": int(matrix[:, pred_k].sum()),
            "test_true_predicted_class": int(matrix[pred_k].sum()),
        },
        "axis_ratio_method": "galaxy_ai.analysis.axis_ratio (second moments, central 96 px)",
    }
    out_path = run_dir / "failure_case.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"{result['summary']}: {len(result['examples'])} examples saved to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
