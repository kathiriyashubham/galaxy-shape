"""Train/eval transforms built from the real config."""

from __future__ import annotations

import numpy as np
import torch

from galaxy_ai.data.transforms import build_eval_transform, build_train_transform


def _random_galaxy_image(size: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, (size, size, 3), dtype=np.uint8)


def test_eval_transform_normalises(cfg) -> None:
    size = cfg["dataset"]["image_size"]
    image = np.full((size, size, 3), 255, dtype=np.uint8)
    out = build_eval_transform(cfg)(image)
    assert out.shape == (3, size, size) and out.dtype == torch.float32
    mean, std = cfg["preprocess"]["mean"], cfg["preprocess"]["std"]
    expected = torch.tensor([(1 - m) / s for m, s in zip(mean, std, strict=True)])
    torch.testing.assert_close(out[:, 0, 0], expected)


def test_eval_transform_low_pass_reduces_pixel_noise(cfg) -> None:
    image = _random_galaxy_image(cfg["dataset"]["image_size"])
    cfg_no_blur = {**cfg, "preprocess": {**cfg["preprocess"], "blur_sigma": 1e-6}}
    blurred = build_eval_transform(cfg)(image)
    raw = build_eval_transform(cfg_no_blur)(image)
    assert blurred.std() < 0.8 * raw.std()


def test_eval_transform_is_deterministic(cfg) -> None:
    image = _random_galaxy_image(cfg["dataset"]["image_size"])
    t = build_eval_transform(cfg)
    torch.testing.assert_close(t(image), t(image))


def test_train_transform_shape_and_randomness(cfg) -> None:
    size = cfg["dataset"]["image_size"]
    image = _random_galaxy_image(size)
    t = build_train_transform(cfg)
    torch.manual_seed(0)
    a = t(image)
    b = t(image)
    assert a.shape == (3, size, size) and a.dtype == torch.float32
    assert not torch.equal(a, b)


def test_train_transform_without_rotation(cfg) -> None:
    cfg["augment"]["rotation"] = False
    t = build_train_transform(cfg)
    assert not any(type(s).__name__ == "RandomRotation" for s in t.transforms)
    assert t(_random_galaxy_image(cfg["dataset"]["image_size"])).shape[0] == 3
