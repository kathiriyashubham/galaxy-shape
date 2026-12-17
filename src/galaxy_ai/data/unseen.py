"""Galaxy Zoo vote labels and Legacy Surveys cutouts for galaxies outside Galaxy10."""

from __future__ import annotations

import http.client
import io
import urllib.parse
import urllib.request
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.neighbors import BallTree

from galaxy_ai.data.galaxy10 import ARCSEC_PER_RAD

UNLABELLED = -1
CUTOUT_MANIFEST = "manifest.csv"


def vote_fraction(cat: pd.DataFrame, question: str, answers: Sequence[str]) -> pd.Series:
    """Fraction of a question's respondents choosing any of ``answers`` (0 if nobody answered)."""
    total = cat[f"{question}_total-votes"]
    votes = sum(cat[f"{question}_{a}"] for a in answers)
    return (votes / total.where(total > 0)).fillna(0.0)


def assign_galaxy10_labels(
    cat: pd.DataFrame, class_names: Sequence[str], threshold: float, min_votes: int
) -> np.ndarray:
    """Give a Galaxy10 class when every vote fraction on its path is >= threshold, else -1."""
    smooth = vote_fraction(cat, "smooth-or-featured", ["smooth"])
    featured = vote_fraction(cat, "smooth-or-featured", ["featured-or-disk"])
    edge_on = vote_fraction(cat, "disk-edge-on", ["yes"])
    arms = vote_fraction(cat, "has-spiral-arms", ["yes"])
    face_on_spiral = (featured >= threshold) & (edge_on < 1 - threshold) & (arms >= threshold)
    unbarred = face_on_spiral & (vote_fraction(cat, "bar", ["no"]) >= threshold)
    edge_disk = (featured >= threshold) & (edge_on >= threshold)
    merger = vote_fraction(cat, "merging", ["merger"]) >= threshold
    rules = {
        "Merging": merger,
        "Disturbed": (vote_fraction(cat, "merging", ["major-disturbance"]) >= threshold) & ~merger,
        "Round Smooth": (smooth >= threshold)
        & (vote_fraction(cat, "how-rounded", ["round"]) >= threshold),
        "In-between Round Smooth": (smooth >= threshold)
        & (vote_fraction(cat, "how-rounded", ["in-between"]) >= threshold),
        "Cigar Shaped Smooth": (smooth >= threshold)
        & (vote_fraction(cat, "how-rounded", ["cigar-shaped"]) >= threshold),
        "Edge-on without Bulge": edge_disk
        & (vote_fraction(cat, "edge-on-bulge", ["none"]) >= threshold),
        "Edge-on with Bulge": edge_disk
        & (vote_fraction(cat, "edge-on-bulge", ["boxy", "rounded"]) >= threshold),
        "Barred Spiral": face_on_spiral
        & (vote_fraction(cat, "bar", ["strong", "weak"]) >= threshold),
        "Unbarred Tight Spiral": unbarred
        & (vote_fraction(cat, "spiral-winding", ["tight"]) >= threshold),
        "Unbarred Loose Spiral": unbarred
        & (vote_fraction(cat, "spiral-winding", ["medium", "loose"]) >= threshold),
    }
    if set(rules) != set(class_names):
        raise ValueError(f"Label rules cover {sorted(rules)}, config has {sorted(class_names)}")

    labels = np.full(len(cat), UNLABELLED, dtype=np.int64)
    for name, condition in rules.items():
        labels[condition.to_numpy() & (labels == UNLABELLED)] = list(class_names).index(name)
    too_few = (cat["smooth-or-featured_total-votes"] < min_votes).to_numpy()
    labels[too_few | cat["wrong_size_warning"].to_numpy(dtype=bool)] = UNLABELLED
    return labels


def nearest_separation_arcsec(
    ra: np.ndarray, dec: np.ndarray, ref_ra: np.ndarray, ref_dec: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return (separation in arcsec, index into ref) of each position's nearest reference."""
    tree = BallTree(np.radians(np.column_stack([ref_dec, ref_ra])), metric="haversine")
    dist, idx = tree.query(np.radians(np.column_stack([dec, ra])), k=1)
    return dist[:, 0] * ARCSEC_PER_RAD, idx[:, 0]


def cutout_url(base_url: str, ra: float, dec: float, layer: str, pixscale: float, size: int) -> str:
    """Build a Legacy Surveys JPEG cutout URL."""
    query = urllib.parse.urlencode(
        {"ra": f"{ra:.6f}", "dec": f"{dec:.6f}", "layer": layer, "pixscale": pixscale, "size": size}
    )
    return f"{base_url}?{query}"


def fetch_bytes(url: str, user_agent: str, timeout_s: float) -> bytes:
    """GET ``url`` and return the body; a cut-off transfer raises ``ConnectionError``."""
    req = urllib.request.Request(url, headers={"User-Agent": user_agent})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        try:
            return resp.read()
        except http.client.HTTPException as err:
            raise ConnectionError(f"Transfer from {url} was cut off: {err!r}") from err


def load_cutout_manifest(set_dir: Path) -> pd.DataFrame:
    """Rows of a cutout set's ``manifest.csv`` that are usable, in ``images.npy`` order."""
    path = set_dir / CUTOUT_MANIFEST
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run scripts/fetch_unseen_galaxies.py first.")
    manifest = pd.read_csv(path)
    return manifest[manifest["status"] == "ok"].reset_index(drop=True)


def decode_cutout(data: bytes, size: int) -> np.ndarray:
    """Decode image bytes to RGB uint8 (size, size, 3); raise if wrongly sized or blank."""
    image = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
    if image.shape != (size, size, 3):
        raise ValueError(f"cutout shape {image.shape}, expected ({size}, {size}, 3)")
    if image.min() == image.max():
        raise ValueError("cutout is blank (outside the survey footprint?)")
    return image
