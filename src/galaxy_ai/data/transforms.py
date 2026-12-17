"""Train and eval transforms (no colour jitter; every pipeline ends with a matching blur)."""

from __future__ import annotations

from typing import Any

import torch
from torchvision.transforms import v2


def float_blur_normalise(
    preprocess: dict[str, Any], sigma: float | tuple[float, float] | None = None
) -> list[v2.Transform]:
    """Scale to [0, 1], blur (fixed sigma, or random if a (min, max) tuple), then normalise."""
    return [
        v2.ToDtype(torch.float32, scale=True),
        v2.GaussianBlur(
            kernel_size=preprocess["blur_kernel"],
            sigma=preprocess["blur_sigma"] if sigma is None else sigma,
        ),
        v2.Normalize(mean=preprocess["mean"], std=preprocess["std"]),
    ]


def build_eval_transform(cfg: dict[str, Any]) -> v2.Compose:
    """Deterministic transform used for validation, test and inference."""
    return v2.Compose([v2.ToImage(), *float_blur_normalise(cfg["preprocess"])])


def build_train_transform(cfg: dict[str, Any]) -> v2.Compose:
    """Training transform: rotation, flips, small crop/zoom, random-sigma blur."""
    aug_cfg = cfg["augment"]
    size = cfg["dataset"]["image_size"]
    steps: list[v2.Transform] = [v2.ToImage()]
    if aug_cfg["rotation"]:
        degrees = aug_cfg["rotation_degrees"]
        steps.append(
            v2.RandomRotation(degrees=(0, degrees), interpolation=v2.InterpolationMode.BILINEAR)
        )
    steps += [
        v2.RandomHorizontalFlip(p=aug_cfg["hflip_p"]),
        v2.RandomVerticalFlip(p=aug_cfg["vflip_p"]),
        v2.RandomResizedCrop(
            size=size, scale=tuple(aug_cfg["crop_scale"]), ratio=(1.0, 1.0), antialias=True
        ),
        *float_blur_normalise(cfg["preprocess"], sigma=tuple(aug_cfg["blur_sigma_range"])),
    ]
    return v2.Compose(steps)
