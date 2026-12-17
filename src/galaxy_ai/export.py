"""Export package (best_model.pth, classes.json, config.json) and loading for inference."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import timm
import torch
from torch import nn
from torchvision.transforms import v2

from galaxy_ai.data.transforms import float_blur_normalise

MODEL_FILE = "best_model.pth"
CLASSES_FILE = "classes.json"
CONFIG_FILE = "config.json"


def export_package(
    model_state: dict[str, torch.Tensor], cfg: dict[str, Any], out_dir: str | Path
) -> Path:
    """Write the self-contained inference package and return its directory."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    class_names = list(cfg["dataset"]["class_names"])
    torch.save(model_state, out / MODEL_FILE)
    (out / CLASSES_FILE).write_text(json.dumps(class_names, indent=2), encoding="utf-8")
    inference_config = {
        "model_name": cfg["model"]["name"],
        "num_classes": len(class_names),
        "image_size": cfg["dataset"]["image_size"],
        "input_format": "RGB uint8, HxWx3, channels from g/r/z bands",
        "resize_interpolation": "bilinear",
        "mean": cfg["preprocess"]["mean"],
        "std": cfg["preprocess"]["std"],
        "blur_sigma": cfg["preprocess"]["blur_sigma"],
        "blur_kernel": cfg["preprocess"]["blur_kernel"],
        "tta_rotations": cfg["evaluation"]["tta_rotations"],
        "top_k": cfg["inference"]["top_k"],
    }
    (out / CONFIG_FILE).write_text(json.dumps(inference_config, indent=2), encoding="utf-8")
    return out


def load_package(
    package_dir: str | Path, device: str | torch.device = "cpu"
) -> tuple[nn.Module, list[str], dict[str, Any]]:
    """Load (model in eval mode, class names, inference config) from an export package."""
    pkg = Path(package_dir)
    missing = [f for f in (MODEL_FILE, CLASSES_FILE, CONFIG_FILE) if not (pkg / f).is_file()]
    if missing:
        raise FileNotFoundError(f"Export package {pkg} is missing {missing}")
    config = json.loads((pkg / CONFIG_FILE).read_text(encoding="utf-8"))
    classes = json.loads((pkg / CLASSES_FILE).read_text(encoding="utf-8"))
    if len(classes) != config["num_classes"]:
        raise ValueError(
            f"classes.json has {len(classes)} names, config says {config['num_classes']}"
        )
    model = timm.create_model(
        config["model_name"], pretrained=False, num_classes=config["num_classes"]
    )
    state = torch.load(pkg / MODEL_FILE, map_location=device, weights_only=True)
    model.load_state_dict(state)
    return model.to(device).eval(), classes, config


def preprocess_for_inference(image: np.ndarray, config: dict[str, Any]) -> torch.Tensor:
    """Turn an RGB uint8 HxWx3 array into a normalised 1xCxHxW tensor per ``config``."""
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError(f"Expected uint8 HxWx3 RGB image, got {image.dtype} {image.shape}")
    size = config["image_size"]
    steps: list[v2.Transform] = [v2.ToImage()]
    if image.shape[:2] != (size, size):
        bilinear = v2.InterpolationMode.BILINEAR
        steps.append(v2.Resize((size, size), interpolation=bilinear, antialias=True))
    steps += float_blur_normalise(config)
    return v2.Compose(steps)(image).unsqueeze(0)


@torch.no_grad()
def predict_top_k(
    model: nn.Module, batch: torch.Tensor, config: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    """Return (top-k probabilities, top-k class indices), each shaped (N, k), with rotation TTA."""
    rotations = config["tta_rotations"]
    probs = torch.stack(
        [
            torch.softmax(model(torch.rot90(batch, k=k * (4 // rotations), dims=(2, 3))), dim=1)
            for k in range(rotations)
        ]
    ).mean(dim=0)
    top = probs.topk(config["top_k"], dim=1)
    return top.values.numpy(), top.indices.numpy()
