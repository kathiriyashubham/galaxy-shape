"""Web app pages, prediction API and the low-precision warning."""

from __future__ import annotations

import copy
import io
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from conftest import SMALL_SIZE
from PIL import Image

from galaxy_ai.data.galaxy10 import convert_h5_to_memmap
from galaxy_ai.export import export_package
from galaxy_ai.metrics.classification import classification_report
from galaxy_ai.models.classifier import build_classifier
from galaxy_ai.webapp import create_app, image_to_array, precision_warning

SAMPLES = [1, 2]


def _metrics_report(cfg: dict, seed: int = 0) -> dict:
    """A real metrics report computed on random predictions for every class."""
    names = cfg["dataset"]["class_names"]
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(len(names)), 5)
    probs = rng.dirichlet(np.ones(len(names)), size=len(labels))
    return classification_report(probs, labels, names, cfg["evaluation"]["ece_bins"])


@pytest.fixture
def client(cfg, small_h5, tmp_path: Path):
    torch.manual_seed(0)
    run_dir = tmp_path / "outputs" / "final_run"
    export_package(build_classifier(cfg, pretrained=False).state_dict(), cfg, run_dir / "export")
    (run_dir / "test_metrics.json").write_text(json.dumps({"tta4": _metrics_report(cfg)}))
    convert_h5_to_memmap(small_h5[0], tmp_path / "proc", 10, SMALL_SIZE, 3, chunk_size=8)
    web_cfg = copy.deepcopy(cfg)
    web_cfg["paths"].update(
        final_run=str(run_dir),
        outputs_dir=str(run_dir.parent),
        processed_dir=str(tmp_path / "proc"),
    )
    web_cfg["webapp"].update(
        sample_indices=SAMPLES, compare_runs=[{"label": "Final model", "run": "final_run"}]
    )
    app = create_app(web_cfg)
    app.testing = True
    return app.test_client()


def _png_bytes(size: int = 64) -> bytes:
    buffer = io.BytesIO()
    image = np.random.default_rng(0).integers(0, 256, (size, size, 3), dtype=np.uint8)
    Image.fromarray(image).save(buffer, format="PNG")
    return buffer.getvalue()


def test_pages_render(client) -> None:
    home = client.get("/")
    assert home.status_code == 200 and b"What shape is this galaxy?" in home.data
    assert all(f"/sample/{i}.png".encode() in home.data for i in SAMPLES)
    report = client.get("/report")
    assert report.status_code == 200 and b"Score per class" in report.data


def test_predict_upload_returns_sorted_top3(client, cfg) -> None:
    response = client.post("/api/predict", data={"image": (io.BytesIO(_png_bytes()), "g.png")})
    assert response.status_code == 200
    top = response.get_json()["top"]
    probs = [row["probability"] for row in top]
    assert len(top) == cfg["inference"]["top_k"]
    assert probs == sorted(probs, reverse=True) and sum(probs) <= 1.0 + 1e-6
    assert all(row["name"] in cfg["dataset"]["class_names"] for row in top)


def test_predict_sample_includes_true_label(client, cfg) -> None:
    data = client.post("/api/predict", data={"sample": "1"}).get_json()
    assert data["true_label"] in cfg["dataset"]["class_names"]
    assert client.get("/sample/1.png").mimetype == "image/png"


def test_predict_rejects_bad_requests(client) -> None:
    assert client.post("/api/predict", data={}).status_code == 400
    not_image = {"image": (io.BytesIO(b"not an image"), "g.png")}
    assert client.post("/api/predict", data=not_image).status_code == 400
    assert client.post("/api/predict", data={"sample": "7"}).status_code == 404
    assert client.get("/sample/7.png").status_code == 404


def test_image_to_array_converts_to_rgb() -> None:
    assert image_to_array(_png_bytes(32)).shape == (32, 32, 3)
    with pytest.raises(ValueError, match="not a readable"):
        image_to_array(b"\x00\x01")


def test_precision_warning_names_the_usual_true_class(cfg) -> None:
    names = cfg["dataset"]["class_names"]
    report = _metrics_report(cfg)
    report["per_class"]["Cigar Shaped Smooth"]["precision"] = 0.75
    matrix = np.zeros((10, 10), dtype=int)
    matrix[3, 4], matrix[4, 4] = 11, 46
    report["confusion_matrix"] = matrix.tolist()
    message = precision_warning("Cigar Shaped Smooth", report, names, threshold=0.8)
    assert "75%" in message and "In-between Round Smooth" in message
    report["per_class"]["Round Smooth"]["precision"] = 0.95
    assert precision_warning("Round Smooth", report, names, threshold=0.8) is None
