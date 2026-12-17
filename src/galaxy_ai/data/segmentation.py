"""Segmentation dataset: DESI images with spiral/bar volunteer-share maps, plus transforms."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision import tv_tensors
from torchvision.transforms import v2

from galaxy_ai.data.transforms import float_blur_normalise

IMAGES_FILE = "images.npy"
TARGETS_FILE = "targets.npy"
INDEX_FILE = "index.csv"
KNOWN_COLUMNS = ("spiral_known", "bar_known")

PairTransform = Callable[[np.ndarray, np.ndarray], tuple[torch.Tensor, torch.Tensor]]


def load_segment_index(segment_dir: str | Path) -> pd.DataFrame:
    """Load ``index.csv`` written by ``scripts/prepare_segmentation.py``."""
    path = Path(segment_dir) / INDEX_FILE
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run scripts/prepare_segmentation.py first.")
    return pd.read_csv(path)


class SegmentPairTransform:
    """Image + target transform; a class so Windows DataLoader workers can pickle it."""

    def __init__(self, cfg: dict[str, Any], train: bool) -> None:
        aug = cfg["augment"]
        self.train = train
        self.geometry = v2.Compose(
            [
                v2.RandomRotation(
                    degrees=(0, aug["rotation_degrees"]),
                    interpolation=v2.InterpolationMode.BILINEAR,
                ),
                v2.RandomHorizontalFlip(p=aug["hflip_p"]),
                v2.RandomVerticalFlip(p=aug["vflip_p"]),
            ]
        )
        sigma = tuple(aug["blur_sigma_range"]) if train else None
        self.photometric = v2.Compose(float_blur_normalise(cfg["preprocess"], sigma=sigma))

    def __call__(self, image: np.ndarray, target: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        img = tv_tensors.Image(torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1))
        mask = tv_tensors.Mask(torch.from_numpy(np.ascontiguousarray(target)))
        if self.train:
            img, mask = self.geometry(img, mask)
        return self.photometric(img), mask.as_subclass(torch.Tensor).float() / 255.0


def build_segment_transform(cfg: dict[str, Any], train: bool) -> PairTransform:
    """Shared rotation/flips in training, then image-only scaling, blur and normalising."""
    return SegmentPairTransform(cfg, train)


class SegmentationDataset(Dataset):
    """Reads images and target maps lazily from the prepared memmaps."""

    def __init__(
        self, segment_dir: str | Path, rows: pd.DataFrame, transform: PairTransform
    ) -> None:
        self.segment_dir = Path(segment_dir)
        for name in (IMAGES_FILE, TARGETS_FILE):
            if not (self.segment_dir / name).is_file():
                raise FileNotFoundError(
                    f"{self.segment_dir / name} not found; run prepare_segmentation.py."
                )
        self.positions = rows["row"].to_numpy(dtype=np.int64)
        self.known = rows[list(KNOWN_COLUMNS)].to_numpy(dtype=np.float32)
        self.transform = transform
        self._images: np.ndarray | None = None
        self._targets: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.positions)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self._images is None:
            self._images = np.load(self.segment_dir / IMAGES_FILE, mmap_mode="r")
            self._targets = np.load(self.segment_dir / TARGETS_FILE, mmap_mode="r")
        row = self.positions[i]
        image, target = self.transform(np.array(self._images[row]), np.array(self._targets[row]))
        return image, target, torch.tensor(self.known[i])

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_images"] = state["_targets"] = None
        return state
