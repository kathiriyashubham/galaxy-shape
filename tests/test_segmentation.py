"""Stage 2: volunteer maps, segmentation dataset/transforms, U-Net, loss and scores."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from astropy.io import fits

from galaxy_ai.config import load_config
from galaxy_ai.data.gz3d import drawing_counts, read_vote_maps
from galaxy_ai.data.segmentation import (
    IMAGES_FILE,
    TARGETS_FILE,
    SegmentationDataset,
    build_segment_transform,
)
from galaxy_ai.metrics.segmentation import (
    binary_scores,
    choose_threshold,
    masked_bce_dice_loss,
    segmentation_report,
    soft_dice,
)
from galaxy_ai.models.segmenter import build_segmenter

ROOT = Path(__file__).resolve().parents[1]
SIZE = 20


@pytest.fixture
def seg_cfg() -> dict:
    return load_config(ROOT / "configs" / "segment.yaml")


def _paths_table(n_rows: int) -> fits.BinTableHDU:
    ids = np.arange(n_rows, dtype=np.float64)
    return fits.BinTableHDU.from_columns(
        [fits.Column(name="classification_id", format="D", array=ids)]
    )


def _write_gz3d_file(path: Path, n_spiral: int, n_bar: int) -> Path:
    """A file with the GZ3D layout: image, 4 count layers, then tables (paths at HDU 9 and 10)."""
    spiral = np.zeros((40, 40))
    spiral[:20, :] = n_spiral  # every spiral volunteer marked the top half
    bar = np.zeros((40, 40))
    hdus = [fits.PrimaryHDU(np.zeros((40, 40, 3), dtype=np.uint8))]
    hdus += [
        fits.ImageHDU(layer) for layer in (np.zeros((40, 40)), np.zeros((40, 40)), spiral, bar)
    ]
    hdus += [_paths_table(1) for _ in range(4)]  # HDU 5-8: metadata tables (not used here)
    hdus += [_paths_table(n_spiral), _paths_table(n_bar)]
    fits.HDUList(hdus).writeto(path)
    return path


def test_vote_maps_share_and_unasked_task(tmp_path: Path) -> None:
    path = _write_gz3d_file(tmp_path / "g.fits", n_spiral=15, n_bar=0)
    assert drawing_counts(path) == (15, 0)
    maps, known = read_vote_maps(path, out_size=SIZE)
    assert maps.shape == (2, SIZE, SIZE) and maps.dtype == np.float32
    assert known.tolist() == [True, False]
    np.testing.assert_allclose(maps[0, : SIZE // 2], 1.0)
    np.testing.assert_allclose(maps[0, SIZE // 2 :], 0.0)
    assert maps[1].max() == 0.0


def _write_segment_set(seg_dir: Path, n: int) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    seg_dir.mkdir()
    np.save(seg_dir / IMAGES_FILE, rng.integers(0, 256, (n, SIZE, SIZE, 3), dtype=np.uint8))
    targets = np.zeros((n, 2, SIZE, SIZE), dtype=np.uint8)
    targets[:, 0, : SIZE // 2] = 255
    np.save(seg_dir / TARGETS_FILE, targets)
    return pd.DataFrame(
        {"row": np.arange(n), "spiral_known": True, "bar_known": np.arange(n) % 2 == 0}
    )


def test_dataset_and_transforms(seg_cfg, tmp_path: Path) -> None:
    rows = _write_segment_set(tmp_path / "seg", n=4)
    eval_ds = SegmentationDataset(tmp_path / "seg", rows, build_segment_transform(seg_cfg, False))
    image, target, known = eval_ds[1]
    assert image.shape == (3, SIZE, SIZE) and image.dtype == torch.float32
    assert target.shape == (2, SIZE, SIZE) and float(target.max()) == 1.0
    assert known.tolist() == [1.0, 0.0]
    torch.testing.assert_close(target[0, : SIZE // 2], torch.ones(SIZE // 2, SIZE))
    train_ds = SegmentationDataset(tmp_path / "seg", rows, build_segment_transform(seg_cfg, True))
    torch.manual_seed(0)
    _, moved, _ = train_ds[0]
    assert moved.shape == (2, SIZE, SIZE) and 0.0 <= float(moved.min()) <= float(moved.max()) <= 1.0
    restored = pickle.loads(pickle.dumps(train_ds))  # Windows DataLoader workers pickle it
    assert restored[0][1].shape == (2, SIZE, SIZE)
    with pytest.raises(FileNotFoundError, match="prepare_segmentation"):
        SegmentationDataset(tmp_path / "missing", rows, build_segment_transform(seg_cfg, False))


def test_unet_output_matches_input_size(seg_cfg) -> None:
    model = build_segmenter(seg_cfg, pretrained=False).eval()
    with torch.no_grad():
        out = model(torch.zeros(2, 3, 64, 64))
    assert out.shape == (2, 2, 64, 64)


def test_loss_ignores_unasked_tasks() -> None:
    torch.manual_seed(0)
    logits = torch.randn(2, 2, 8, 8)
    target = torch.rand(2, 2, 8, 8)
    known = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    changed = target.clone()
    changed[:, 1] = 1.0 - changed[:, 1]  # change only the unasked bar maps
    base = masked_bce_dice_loss(logits, target, known, dice_weight=1.0)
    torch.testing.assert_close(base, masked_bce_dice_loss(logits, changed, known, dice_weight=1.0))
    perfect = masked_bce_dice_loss(
        torch.full_like(logits, 20.0), torch.ones_like(target), known, 1.0
    )
    assert perfect < 0.05 < base


def test_scores_and_threshold_choice() -> None:
    targets = np.zeros((3, 2, 4, 4), dtype=np.float32)
    targets[:, 0, :2] = 1.0
    known = np.array([[True, False]] * 3)
    probs = targets * 0.7 + 0.1  # marked pixels 0.8, others 0.1
    np.testing.assert_allclose(soft_dice(targets, targets, known)[0], 1.0)
    scores = binary_scores(probs, targets, known, pred_threshold=0.5, target_threshold=0.5, task=0)
    assert scores["dice"] == pytest.approx(1.0) and scores["iou"] == pytest.approx(1.0)
    assert binary_scores(probs, targets, known, 0.9, 0.5, 0)["recall"] == pytest.approx(0.0)
    grid = np.array([0.05, 0.5, 0.9])
    assert choose_threshold(probs, targets, known, 0.5, 0, grid) == 0.5
    report = segmentation_report(probs, targets, known, [0.5, 0.5], [0.2, 0.5], ("spiral", "bar"))
    assert report["spiral"]["galaxies"] == 3 and report["bar"]["galaxies"] == 0
    assert report["spiral"]["target_threshold"] == 0.2 and report["spiral"][
        "dice"
    ] == pytest.approx(1)
