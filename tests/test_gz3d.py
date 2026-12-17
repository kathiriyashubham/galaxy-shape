"""Galaxy Zoo: 3D metadata loading, galaxy selection, checksums and cutout scale."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from galaxy_ai.data.gz3d import (
    desi_pixscale,
    load_gz3d_metadata,
    mask_file_name,
    read_sha1sums,
    select_annotated_galaxies,
)


def _write_metadata(path: Path) -> Path:
    columns = [
        fits.Column(
            name="file_name",
            format="26A",
            array=np.array(["1-1_37_10.fits", "1-2_61_11.fits", "1-3_19_12.fits"]),
        ),
        fits.Column(name="ra", format="D", array=np.array([10.0, 20.0, 30.0])),
        fits.Column(name="GZ_spiral_votes", format="I", array=np.array([5, 0, 2])),
        fits.Column(name="GZ_bar_votes", format="I", array=np.array([0, 3, 1])),
    ]
    fits.BinTableHDU.from_columns(columns).writeto(path)
    return path


def test_metadata_loads_in_native_byte_order(tmp_path: Path) -> None:
    meta = load_gz3d_metadata(_write_metadata(tmp_path / "meta.fits"))
    assert len(meta) == 3 and meta["ra"].dtype.byteorder in ("=", "|", "<")
    assert meta.sort_values("ra")["ra"].tolist() == [10.0, 20.0, 30.0]


def test_select_annotated_galaxies_uses_either_vote(tmp_path: Path) -> None:
    meta = load_gz3d_metadata(_write_metadata(tmp_path / "meta.fits"))
    assert select_annotated_galaxies(meta, min_votes=3)["ra"].tolist() == [10.0, 20.0]
    assert len(select_annotated_galaxies(meta, min_votes=1)) == 3


def test_missing_metadata_file_is_explained(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="download_gz3d"):
        load_gz3d_metadata(tmp_path / "missing.fits")


def test_mask_file_name_and_sha1sums(tmp_path: Path) -> None:
    assert mask_file_name("1-100010_37_14715414.fits ") == "gz3d_1-100010_37_14715414.fits.gz"
    listing = tmp_path / "sums.sha1sum"
    listing.write_text("abc123  gz3d_a.fits.gz\ndef456  gz3d_b.fits.gz\n", encoding="utf-8")
    assert read_sha1sums(listing) == {"gz3d_a.fits.gz": "ABC123", "gz3d_b.fits.gz": "DEF456"}
    listing.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="No checksums"):
        read_sha1sums(listing)


def test_desi_pixscale_covers_the_mask_field() -> None:
    assert desi_pixscale(525, 0.099, 224) * 224 == pytest.approx(525 * 0.099)
