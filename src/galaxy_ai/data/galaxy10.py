"""Galaxy10 DECaLS: h5 validation, conversion to a .npy memmap, duplicate detection, Dataset."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import torch
from sklearn.neighbors import BallTree
from torch.utils.data import Dataset

IMAGES_KEY = "images"
LABELS_KEY = "ans"
META_KEYS = ("ra", "dec", "redshift", "pxscale")
IMAGES_FILE = "images.npy"
METADATA_FILE = "metadata.csv"
ARCSEC_PER_RAD = 180.0 / np.pi * 3600.0


def describe_h5(h5_path: str | Path) -> dict[str, dict[str, Any]]:
    """Return ``{key: {"shape": ..., "dtype": ...}}`` for every dataset in the h5 file."""
    with h5py.File(h5_path, "r") as f:
        return {k: {"shape": tuple(f[k].shape), "dtype": str(f[k].dtype)} for k in f.keys()}


def _check_structure(f: h5py.File, num_classes: int, image_size: int, channels: int) -> int:
    missing = [k for k in (IMAGES_KEY, LABELS_KEY, *META_KEYS) if k not in f]
    if missing:
        raise KeyError(f"h5 file is missing keys {missing}; found {list(f.keys())}")
    images = f[IMAGES_KEY]
    expected_tail = (image_size, image_size, channels)
    if images.ndim != 4 or tuple(images.shape[1:]) != expected_tail:
        raise ValueError(f"images shape {images.shape}, expected (N, {expected_tail})")
    if images.dtype != np.uint8:
        raise ValueError(f"images dtype {images.dtype}, expected uint8")
    n = images.shape[0]
    for key in (LABELS_KEY, *META_KEYS):
        if f[key].shape != (n,):
            raise ValueError(f"'{key}' shape {f[key].shape}, expected ({n},)")
    labels = f[LABELS_KEY][:]
    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(f"labels dtype {labels.dtype} is not an integer type")
    if labels.min() < 0 or labels.max() >= num_classes:
        raise ValueError(
            f"labels span [{labels.min()}, {labels.max()}], expected [0, {num_classes})"
        )
    return n


def convert_h5_to_memmap(
    h5_path: str | Path,
    out_dir: str | Path,
    num_classes: int,
    image_size: int,
    channels: int,
    chunk_size: int,
) -> pd.DataFrame:
    """Validate the h5 file, write ``images.npy`` and ``metadata.csv``, return the metadata."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with h5py.File(h5_path, "r") as f:
        n = _check_structure(f, num_classes, image_size, channels)
        images = f[IMAGES_KEY]
        target = np.lib.format.open_memmap(
            out / IMAGES_FILE, mode="w+", dtype=np.uint8, shape=images.shape
        )
        blank = np.zeros(n, dtype=bool)
        pixel_std = np.zeros(n, dtype=np.float32)
        pixel_hash = np.empty(n, dtype=object)
        for start in range(0, n, chunk_size):
            block = images[start : start + chunk_size]
            target[start : start + len(block)] = block
            flat = block.reshape(len(block), -1)
            blank[start : start + len(block)] = flat.min(axis=1) == flat.max(axis=1)
            pixel_std[start : start + len(block)] = flat.std(axis=1)
            pixel_hash[start : start + len(block)] = [hashlib.sha1(row).hexdigest() for row in flat]
        target.flush()
        del target
        meta = pd.DataFrame(
            {
                "index": np.arange(n),
                "label": f[LABELS_KEY][:].astype(np.int64),
                **{k: f[k][:].astype(np.float64) for k in META_KEYS},
                "blank": blank,
                "pixel_std": pixel_std,
                "pixel_hash": pixel_hash,
            }
        )
    meta.to_csv(out / METADATA_FILE, index=False)
    return meta


def conflicting_identical_mask(pixel_hash: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """True for every image whose exact pixels also appear in the file with a different label."""
    frame = pd.DataFrame({"hash": pixel_hash, "label": labels})
    n_labels = frame.groupby("hash")["label"].transform("nunique")
    return (n_labels > 1).to_numpy()


def load_metadata(processed_dir: str | Path) -> pd.DataFrame:
    """Load ``metadata.csv`` written by :func:`convert_h5_to_memmap`."""
    path = Path(processed_dir) / METADATA_FILE
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run scripts/prepare_galaxy10.py first.")
    return pd.read_csv(path)


def find_duplicate_groups(ra: np.ndarray, dec: np.ndarray, radius_arcsec: float) -> np.ndarray:
    """Return a group id per row; positions within ``radius_arcsec`` share a group."""
    ra = np.asarray(ra, dtype=np.float64)
    dec = np.asarray(dec, dtype=np.float64)
    if ra.shape != dec.shape or ra.ndim != 1:
        raise ValueError(f"ra {ra.shape} and dec {dec.shape} must be equal-length 1-D arrays")
    if not (np.isfinite(ra).all() and np.isfinite(dec).all()):
        raise ValueError("ra/dec contain non-finite values")

    coords = np.radians(np.column_stack([dec, ra]))  # haversine expects (lat, lon)
    tree = BallTree(coords, metric="haversine")
    neighbours = tree.query_radius(coords, r=radius_arcsec / ARCSEC_PER_RAD)

    parent = np.arange(len(ra))

    def find_group_root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, nbrs in enumerate(neighbours):
        for j in nbrs:
            ri, rj = find_group_root(i), find_group_root(int(j))
            if ri != rj:
                parent[max(ri, rj)] = min(ri, rj)
    roots = np.array([find_group_root(i) for i in range(len(ra))])
    _, group_ids = np.unique(roots, return_inverse=True)
    return group_ids.astype(np.int64)


class Galaxy10Dataset(Dataset):
    """Reads images lazily from the ``images.npy`` memmap so DataLoader workers share pages."""

    def __init__(
        self,
        images_path: str | Path,
        indices: np.ndarray,
        labels: np.ndarray,
        transform: Callable[[np.ndarray], torch.Tensor],
    ) -> None:
        if len(indices) != len(labels):
            raise ValueError(f"{len(indices)} indices but {len(labels)} labels")
        self.images_path = str(images_path)
        if not Path(self.images_path).is_file():
            raise FileNotFoundError(f"{self.images_path} not found; run prepare_galaxy10.py.")
        self.indices = np.asarray(indices, dtype=np.int64)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.transform = transform
        self._images: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        if self._images is None:
            self._images = np.load(self.images_path, mmap_mode="r")
        image = np.array(self._images[self.indices[i]])
        return self.transform(image), int(self.labels[i])

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_images"] = None
        return state
