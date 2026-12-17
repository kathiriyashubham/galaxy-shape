"""Shared fixtures: the real project config and a small h5 file with the Galaxy10 layout."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest

from galaxy_ai.config import load_config

ROOT = Path(__file__).resolve().parents[1]
SMALL_SIZE = 16


@pytest.fixture
def cfg() -> dict[str, Any]:
    return load_config(ROOT / "configs" / "classify.yaml")


def write_h5(path: Path, images: np.ndarray, labels: np.ndarray) -> Path:
    n = len(images)
    rng = np.random.default_rng(0)
    with h5py.File(path, "w") as f:
        f["images"] = images
        f["ans"] = labels
        f["ra"] = rng.uniform(0, 360, n)
        f["dec"] = rng.uniform(-30, 30, n)
        f["redshift"] = rng.uniform(0, 0.2, n)
        f["pxscale"] = np.full(n, 0.262)
    return path


@pytest.fixture
def small_h5(tmp_path: Path) -> tuple[Path, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(1)
    images = rng.integers(0, 256, size=(20, SMALL_SIZE, SMALL_SIZE, 3), dtype=np.uint8)
    images[3] = 7  # one blank image
    labels = np.arange(20, dtype=np.uint8) % 10
    return write_h5(tmp_path / "small.h5", images, labels), images, labels
