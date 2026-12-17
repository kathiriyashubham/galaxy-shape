"""h5 validation/conversion, duplicate grouping and the memmap Dataset."""

from __future__ import annotations

import pickle
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
from conftest import SMALL_SIZE, write_h5

from galaxy_ai.data.galaxy10 import (
    IMAGES_FILE,
    Galaxy10Dataset,
    conflicting_identical_mask,
    convert_h5_to_memmap,
    describe_h5,
    find_duplicate_groups,
    load_metadata,
)


def test_conversion_round_trip(small_h5, tmp_path: Path) -> None:
    path, images, labels = small_h5
    meta = convert_h5_to_memmap(path, tmp_path / "proc", 10, SMALL_SIZE, 3, chunk_size=6)
    stored = np.load(tmp_path / "proc" / IMAGES_FILE, mmap_mode="r")
    assert stored.dtype == np.uint8
    np.testing.assert_array_equal(stored, images)
    np.testing.assert_array_equal(meta["label"], labels)
    assert meta["blank"].tolist() == [i == 3 for i in range(20)]
    assert len(load_metadata(tmp_path / "proc")) == 20
    assert describe_h5(path)["images"]["shape"] == (20, SMALL_SIZE, SMALL_SIZE, 3)


def test_rejects_out_of_range_labels(tmp_path: Path) -> None:
    images = np.zeros((4, SMALL_SIZE, SMALL_SIZE, 3), dtype=np.uint8)
    path = write_h5(tmp_path / "bad.h5", images, np.array([0, 1, 2, 10]))
    with pytest.raises(ValueError, match="labels span"):
        convert_h5_to_memmap(path, tmp_path / "proc", 10, SMALL_SIZE, 3, 2)


def test_rejects_wrong_image_shape(tmp_path: Path) -> None:
    images = np.zeros((4, SMALL_SIZE, SMALL_SIZE + 1, 3), dtype=np.uint8)
    path = write_h5(tmp_path / "bad.h5", images, np.zeros(4, dtype=np.uint8))
    with pytest.raises(ValueError, match="images shape"):
        convert_h5_to_memmap(path, tmp_path / "proc", 10, SMALL_SIZE, 3, 2)


def test_rejects_missing_key(small_h5, tmp_path: Path) -> None:
    path, _, _ = small_h5
    with h5py.File(path, "a") as f:
        del f["redshift"]
    with pytest.raises(KeyError, match="redshift"):
        convert_h5_to_memmap(path, tmp_path / "proc", 10, SMALL_SIZE, 3, 2)


def test_conflicting_identical_images(small_h5, tmp_path: Path) -> None:
    path, images, labels = small_h5
    images[7] = images[5]  # identical pixels, labels 7 vs 5 -> conflict
    images[15] = images[5]  # identical pixels, label 5 -> same as #5
    images[12] = images[2]  # identical pixels, label 2 -> same as #2, no conflict
    write_h5(path, images, labels)
    meta = convert_h5_to_memmap(path, tmp_path / "proc", 10, SMALL_SIZE, 3, 8)
    mask = conflicting_identical_mask(meta["pixel_hash"].to_numpy(), meta["label"].to_numpy())
    assert np.flatnonzero(mask).tolist() == [5, 7, 15]


def test_duplicate_groups_respect_radius() -> None:
    arcsec = 1 / 3600
    ra = np.array([10.0, 10.0 + 0.5 * arcsec, 10.0 + 5 * arcsec, 200.0, 200.0])
    dec = np.array([5.0, 5.0, 5.0, -20.0, -20.0])
    groups = find_duplicate_groups(ra, dec, radius_arcsec=1.0)
    assert groups[0] == groups[1]
    assert groups[2] != groups[0]
    assert groups[3] == groups[4]
    assert len(np.unique(groups)) == 3


def test_dataset_reads_memmap(small_h5, tmp_path: Path) -> None:
    path, images, labels = small_h5
    convert_h5_to_memmap(path, tmp_path / "proc", 10, SMALL_SIZE, 3, 8)
    ds = Galaxy10Dataset(
        tmp_path / "proc" / IMAGES_FILE,
        np.array([5, 2]),
        labels[[5, 2]],
        transform=torch.from_numpy,
    )
    image, label = ds[0]
    assert len(ds) == 2
    assert label == labels[5]
    np.testing.assert_array_equal(image.numpy(), images[5])
    restored = pickle.loads(pickle.dumps(ds))
    assert restored._images is None
    np.testing.assert_array_equal(restored[1][0].numpy(), images[2])


def test_dataset_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        Galaxy10Dataset(tmp_path / "nope.npy", np.array([0]), np.array([0]), transform=torch.tensor)
