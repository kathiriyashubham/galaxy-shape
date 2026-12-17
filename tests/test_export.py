"""Export round-trip, inference preprocessing and staged unfreezing."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from galaxy_ai.data.transforms import build_eval_transform
from galaxy_ai.export import (
    CLASSES_FILE,
    CONFIG_FILE,
    export_package,
    load_package,
    predict_top_k,
    preprocess_for_inference,
)
from galaxy_ai.models.classifier import build_classifier, set_trainable


@pytest.fixture
def model(cfg):
    torch.manual_seed(0)
    return build_classifier(cfg, pretrained=False).eval()


def test_round_trip_gives_identical_outputs(cfg, model, tmp_path: Path) -> None:
    pkg = export_package(model.state_dict(), cfg, tmp_path / "export")
    loaded, classes, config = load_package(pkg)
    assert classes == cfg["dataset"]["class_names"]
    assert json.loads((pkg / CLASSES_FILE).read_text()) == classes
    assert config["mean"] == cfg["preprocess"]["mean"]
    image = np.random.default_rng(0).integers(0, 256, (300, 280, 3), dtype=np.uint8)
    batch = preprocess_for_inference(image, config)
    assert batch.shape == (1, 3, config["image_size"], config["image_size"])
    with torch.no_grad():
        torch.testing.assert_close(loaded(batch), model(batch))
    probs, idx = predict_top_k(loaded, batch, config)
    assert probs.shape == idx.shape == (1, config["top_k"])
    assert np.all(np.diff(probs[0]) <= 0) and probs.sum() <= 1.0 + 1e-6


def test_inference_preprocessing_matches_eval_transform(cfg, model, tmp_path: Path) -> None:
    pkg = export_package(model.state_dict(), cfg, tmp_path / "export")
    _, _, config = load_package(pkg)
    size = cfg["dataset"]["image_size"]
    image = np.random.default_rng(1).integers(0, 256, (size, size, 3), dtype=np.uint8)
    torch.testing.assert_close(
        preprocess_for_inference(image, config)[0], build_eval_transform(cfg)(image)
    )


def test_load_package_reports_missing_files(cfg, model, tmp_path: Path) -> None:
    pkg = export_package(model.state_dict(), cfg, tmp_path / "export")
    (pkg / CONFIG_FILE).unlink()
    with pytest.raises(FileNotFoundError, match="config.json"):
        load_package(pkg)


def test_preprocess_rejects_grayscale() -> None:
    with pytest.raises(ValueError, match="RGB"):
        preprocess_for_inference(np.zeros((8, 8), dtype=np.uint8), {"image_size": 8})


def test_set_trainable_modes(model) -> None:
    total = sum(p.numel() for p in model.parameters())
    head = set_trainable(model, "head")
    last = set_trainable(model, "last_blocks", last_blocks=2)
    everything = set_trainable(model, "all")
    assert 0 < head < last < everything == total
    with pytest.raises(ValueError):
        set_trainable(model, "encoder")
