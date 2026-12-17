"""Galaxy Zoo: 3D volunteer masks: galaxy selection, checksums and matching DESI cutouts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits
from PIL import Image

TASKS = ("spiral", "bar")
MASKS_SUBDIR = "masks"
SPIRAL_HDU, BAR_HDU = 3, 4
SPIRAL_PATHS_HDU, BAR_PATHS_HDU = 9, 10


def load_gz3d_metadata(path: Path) -> pd.DataFrame:
    """Read ``gz3d_metadata.fits`` into a DataFrame (one row per galaxy)."""
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run scripts/download_gz3d.py first.")
    with fits.open(path) as hdul:
        table = hdul[1].data
        columns = {}
        for name in table.columns.names:
            values = np.asarray(table[name])
            columns[name] = values.astype(values.dtype.newbyteorder("="))  # FITS is big-endian
        return pd.DataFrame(columns)


def select_annotated_galaxies(meta: pd.DataFrame, min_votes: int) -> pd.DataFrame:
    """Pre-filter: galaxies with at least ``min_votes`` Galaxy Zoo 2 spiral or bar votes."""
    keep = (meta["GZ_spiral_votes"] >= min_votes) | (meta["GZ_bar_votes"] >= min_votes)
    return meta[keep].reset_index(drop=True)


def mask_file_name(meta_file_name: str) -> str:
    """Server file name for a metadata ``file_name`` (adds the ``gz3d_`` prefix and ``.gz``)."""
    return f"gz3d_{meta_file_name.strip()}.gz"


def read_sha1sums(path: Path) -> dict[str, str]:
    """Parse a ``sha1sum`` listing into {file name: upper-case SHA1}."""
    sums = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        digest, _, name = line.strip().partition("  ")
        if name:
            sums[name.strip()] = digest.upper()
    if not sums:
        raise ValueError(f"No checksums found in {path}")
    return sums


def desi_pixscale(mask_size: int, mask_pixscale: float, image_size: int) -> float:
    """DESI pixel scale (arcsec/px) that covers the mask's field in ``image_size`` pixels."""
    return mask_size * mask_pixscale / image_size


def drawing_counts(path: Path) -> tuple[int, int]:
    """Number of volunteers shown the spiral and the bar drawing task (0 = task not asked)."""
    with fits.open(path) as hdul:
        return len(hdul[SPIRAL_PATHS_HDU].data), len(hdul[BAR_PATHS_HDU].data)


def read_vote_maps(path: Path, out_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (maps, known): per task the share of volunteers who marked each pixel, resized.

    ``maps`` is float32 (2, out_size, out_size) in [0, 1] for (spiral, bar); ``known`` says
    whether volunteers were asked that task (an unasked task's map is all zeros).
    """
    maps, known = [], []
    with fits.open(path) as hdul:
        for layer_hdu, paths_hdu in ((SPIRAL_HDU, SPIRAL_PATHS_HDU), (BAR_HDU, BAR_PATHS_HDU)):
            n_volunteers = len(hdul[paths_hdu].data)
            counts = np.asarray(hdul[layer_hdu].data, dtype=np.float32)
            share = np.clip(counts / max(n_volunteers, 1), 0.0, 1.0)
            resized = Image.fromarray(share, mode="F").resize((out_size, out_size), Image.BOX)
            maps.append(np.asarray(resized, dtype=np.float32))
            known.append(n_volunteers > 0)
    return np.stack(maps), np.array(known)
