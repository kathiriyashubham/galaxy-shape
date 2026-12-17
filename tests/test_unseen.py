"""Unseen-set label rules, sky matching, cutout decoding and download checksums."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from galaxy_ai.data.unseen import (
    UNLABELLED,
    assign_galaxy10_labels,
    cutout_url,
    decode_cutout,
    nearest_separation_arcsec,
    vote_fraction,
)
from galaxy_ai.download import file_digest

QUESTIONS = {
    "smooth-or-featured": ["smooth", "featured-or-disk", "artifact"],
    "disk-edge-on": ["yes", "no"],
    "has-spiral-arms": ["yes", "no"],
    "bar": ["strong", "weak", "no"],
    "how-rounded": ["round", "in-between", "cigar-shaped"],
    "edge-on-bulge": ["boxy", "none", "rounded"],
    "spiral-winding": ["tight", "medium", "loose"],
    "merging": ["none", "minor-disturbance", "major-disturbance", "merger"],
}


def catalogue_row(votes: dict[str, dict[str, int]], warning: bool = False) -> dict:
    """One catalogue row: ``votes[question][answer]`` counts, totals summed, others zero."""
    row: dict = {"wrong_size_warning": warning}
    for q, answers in QUESTIONS.items():
        counts = {a: votes.get(q, {}).get(a, 0) for a in answers}
        row.update({f"{q}_{a}": c for a, c in counts.items()})
        row[f"{q}_total-votes"] = sum(counts.values())
    return row


QUIET = {"merging": {"none": 40}}
ROUND = {"smooth-or-featured": {"smooth": 38, "featured-or-disk": 2}, "how-rounded": {"round": 36}}
FACE_ON = {
    "smooth-or-featured": {"featured-or-disk": 40},
    "disk-edge-on": {"no": 40},
    "has-spiral-arms": {"yes": 38, "no": 2},
}


def test_vote_fraction_handles_unasked_question() -> None:
    cat = pd.DataFrame([catalogue_row({**ROUND, **QUIET})])
    assert vote_fraction(cat, "how-rounded", ["round"]).iloc[0] == pytest.approx(1.0)
    assert vote_fraction(cat, "bar", ["strong", "weak"]).iloc[0] == 0.0  # nobody asked


def test_assign_galaxy10_labels_rules(cfg: dict) -> None:
    names = cfg["dataset"]["class_names"]
    rows = [
        catalogue_row({**ROUND, **QUIET}),
        catalogue_row({**FACE_ON, "bar": {"strong": 20, "weak": 10, "no": 8}, **QUIET}),
        catalogue_row(
            {**FACE_ON, "bar": {"no": 38}, "spiral-winding": {"medium": 20, "loose": 15}, **QUIET}
        ),
        catalogue_row({**ROUND, "merging": {"merger": 30, "none": 10}}),
        catalogue_row(
            {"smooth-or-featured": {"smooth": 20, "featured-or-disk": 20}, **QUIET}
        ),  # ambiguous
        catalogue_row(
            {"smooth-or-featured": {"smooth": 5}, "how-rounded": {"round": 5}}
        ),  # few votes
        catalogue_row({**ROUND, **QUIET}, warning=True),
    ]
    labels = assign_galaxy10_labels(pd.DataFrame(rows), names, threshold=0.6, min_votes=35)
    expected = [
        names.index("Round Smooth"),
        names.index("Barred Spiral"),
        names.index("Unbarred Loose Spiral"),
        names.index("Merging"),
        UNLABELLED,
        UNLABELLED,
        UNLABELLED,
    ]
    assert labels.tolist() == expected


def test_assign_rejects_mismatched_class_names() -> None:
    cat = pd.DataFrame([catalogue_row(ROUND)])
    with pytest.raises(ValueError, match="Label rules"):
        assign_galaxy10_labels(cat, ["Round Smooth"], 0.6, 1)


def test_nearest_separation_arcsec() -> None:
    ref_ra, ref_dec = np.array([10.0, 50.0]), np.array([0.0, 20.0])
    sep, idx = nearest_separation_arcsec(
        np.array([10.0 + 10 / 3600, 50.0]), np.array([0.0, 20.0]), ref_ra, ref_dec
    )
    assert idx.tolist() == [0, 1]
    assert sep[0] == pytest.approx(10.0, rel=1e-3)
    assert sep[1] == pytest.approx(0.0, abs=1e-6)


def test_cutout_url() -> None:
    url = cutout_url("https://example.org/cutout", 1.5, -2.25, "ls-dr8", 0.262, 256)
    assert (
        url
        == "https://example.org/cutout?ra=1.500000&dec=-2.250000&layer=ls-dr8&pixscale=0.262&size=256"
    )


def _encode_jpeg(array: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(array).save(buf, format="JPEG")
    return buf.getvalue()


def test_decode_cutout_validates() -> None:
    rng = np.random.default_rng(0)
    good = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
    assert decode_cutout(_encode_jpeg(good), 32).shape == (32, 32, 3)
    with pytest.raises(ValueError, match="shape"):
        decode_cutout(_encode_jpeg(good), 64)
    with pytest.raises(ValueError, match="blank"):
        decode_cutout(_encode_jpeg(np.zeros((32, 32, 3), dtype=np.uint8)), 32)


def test_file_digest(tmp_path: Path) -> None:
    path = tmp_path / "f.bin"
    path.write_bytes(b"galaxy" * 1000)
    assert file_digest(path, "md5") == hashlib.md5(b"galaxy" * 1000).hexdigest().upper()
