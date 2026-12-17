"""Image measurements used to explain model mistakes."""

from __future__ import annotations

import numpy as np


def axis_ratio(image: np.ndarray, crop: int = 96, clip_sigma: float = 3.0) -> float:
    """Galaxy b/a from intensity-weighted second moments of the central ``crop`` pixels.

    The grey image is background-subtracted (median) and pixels below ``clip_sigma`` times
    the standard deviation are ignored, so mostly the galaxy's own light is measured.
    """
    grey = np.asarray(image, dtype=np.float64)
    if grey.ndim == 3:
        grey = grey.mean(axis=2)
    h, w = grey.shape
    top, left = (h - crop) // 2, (w - crop) // 2
    patch = np.clip(grey[top : top + crop, left : left + crop] - np.median(grey), 0, None)
    patch[patch < clip_sigma * patch.std()] = 0
    if patch.sum() == 0:
        raise ValueError("No galaxy light above the clip level in the central crop")
    y, x = np.mgrid[:crop, :crop]
    cov = np.cov(np.vstack([x.ravel(), y.ravel()]), aweights=patch.ravel())
    minor, major = np.linalg.eigvalsh(cov)
    return float(np.sqrt(minor / major))
