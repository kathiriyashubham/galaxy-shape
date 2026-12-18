"""Flask web app: upload one or more galaxy images, get the top-3 classes (CPU), view the report."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from flask import Flask, abort, jsonify, render_template, request, send_file
from PIL import Image, UnidentifiedImageError

from galaxy_ai.data.galaxy10 import IMAGES_FILE, load_metadata
from galaxy_ai.export import load_package, predict_top_k, preprocess_for_inference


def read_json(path: Path) -> dict[str, Any]:
    """Read a JSON file, with a clear error if an evaluation step has not been run."""
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run the evaluation scripts first.")
    return json.loads(path.read_text(encoding="utf-8"))


def precision_warning(
    top_class: str, report: dict[str, Any], class_names: list[str], threshold: float
) -> str | None:
    """Explain a prediction of a class whose test precision is below ``threshold``, else None."""
    precision = report["per_class"][top_class]["precision"]
    if precision >= threshold:
        return None
    k = class_names.index(top_class)
    column = np.asarray(report["confusion_matrix"])[:, k].copy()
    column[k] = 0
    usual_truth = class_names[int(column.argmax())]
    return (
        f"Known weak spot: on the test set only {precision:.0%} of “{top_class}” predictions "
        f"were right; the rest were most often really “{usual_truth}”. Check the second guess."
    )


def image_to_array(data: bytes) -> np.ndarray:
    """Decode uploaded bytes into an RGB uint8 array (raises ValueError if not an image)."""
    try:
        with Image.open(io.BytesIO(data)) as img:
            return np.array(img.convert("RGB"), dtype=np.uint8)
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as err:
        raise ValueError("The file is not a readable PNG or JPG image.") from err


def create_app(cfg: dict[str, Any]) -> Flask:
    """Build the app around the final model's export package and evaluation results."""
    web_cfg = cfg["webapp"]
    run_dir = Path(cfg["paths"]["final_run"])
    outputs_dir = Path(cfg["paths"]["outputs_dir"])
    tta_key = f"tta{cfg['evaluation']['tta_rotations']}"
    torch.set_grad_enabled(False)
    model, class_names, inference_cfg = load_package(run_dir / "export", device="cpu")
    test_report = read_json(run_dir / "test_metrics.json")[tta_key]
    unseen_path = run_dir / "unseen_metrics.json"
    unseen_report = (
        read_json(unseen_path)[f"unseen_cutouts/{tta_key}"] if unseen_path.is_file() else None
    )

    images_path = Path(cfg["paths"]["processed_dir"]) / IMAGES_FILE
    sample_labels: dict[int, str] = {}
    if images_path.is_file():
        labels = load_metadata(cfg["paths"]["processed_dir"]).set_index("index")["label"]
        sample_labels = {i: class_names[int(labels[i])] for i in web_cfg["sample_indices"]}

    def classify(array: np.ndarray) -> dict[str, Any]:
        probs, idx = predict_top_k(
            model, preprocess_for_inference(array, inference_cfg), inference_cfg
        )
        top = [
            {"name": class_names[int(i)], "probability": float(p)}
            for p, i in zip(probs[0], idx[0], strict=True)
        ]
        warning = precision_warning(
            top[0]["name"], test_report, class_names, web_cfg["precision_warning_below"]
        )
        return {"top": top, "warning": warning}

    max_file_bytes = web_cfg["max_upload_mb"] * 2**20
    max_batch = web_cfg["max_batch_images"]

    def read_upload(upload: Any) -> np.ndarray:
        """Decode one uploaded file, enforcing the per-image size limit."""
        data = upload.read()
        if len(data) > max_file_bytes:
            raise ValueError(f"The image is larger than {web_cfg['max_upload_mb']} MB.")
        return image_to_array(data)

    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = web_cfg["max_batch_mb"] * 2**20

    @app.get("/")
    def classifier_page() -> str:
        samples = [{"index": i, "label": name} for i, name in sample_labels.items()]
        return render_template(
            "index.html",
            samples=samples,
            test_accuracy=test_report["accuracy"],
            test_macro_f1=test_report["macro_f1"],
            unseen_accuracy=None if unseen_report is None else unseen_report["accuracy"],
            n_test=sum(c["support"] for c in test_report["per_class"].values()),
            n_unseen=None
            if unseen_report is None
            else sum(c["support"] for c in unseen_report["per_class"].values()),
            n_classes=len(class_names),
            max_batch=max_batch,
        )

    @app.get("/sample/<int:index>.png")
    def sample_image(index: int):
        if index not in sample_labels:
            abort(404)
        buffer = io.BytesIO()
        Image.fromarray(np.load(images_path, mmap_mode="r")[index]).save(buffer, format="PNG")
        buffer.seek(0)
        return send_file(buffer, mimetype="image/png")

    @app.post("/api/predict")
    def predict_api():
        if "sample" in request.form:
            index = int(request.form["sample"])
            if index not in sample_labels:
                return jsonify(error="Unknown sample galaxy."), 404
            result = classify(np.array(np.load(images_path, mmap_mode="r")[index]))
            result["true_label"] = sample_labels[index]
            return jsonify(result)
        upload = request.files.get("image")
        if upload is None or upload.filename == "":
            return jsonify(error="Choose an image file first."), 400
        try:
            array = read_upload(upload)
        except ValueError as err:
            status = 413 if "larger than" in str(err) else 400
            return jsonify(error=str(err)), status
        return jsonify(classify(array))

    @app.post("/api/predict-batch")
    def predict_batch_api():
        uploads = [u for u in request.files.getlist("images") if u.filename]
        if not uploads:
            return jsonify(error="Choose one or more image files first."), 400
        if len(uploads) > max_batch:
            return jsonify(error=f"Choose at most {max_batch} images at a time."), 400
        results = []
        for upload in uploads:
            try:
                results.append({"filename": upload.filename, **classify(read_upload(upload))})
            except ValueError as err:
                results.append({"filename": upload.filename, "error": str(err)})
        counts = {name: 0 for name in class_names}
        for result in results:
            if "top" in result:
                counts[result["top"][0]["name"]] += 1
        return jsonify(results=results, counts=counts)

    @app.errorhandler(413)
    def too_large(_err):
        message = f"The upload is larger than {web_cfg['max_batch_mb']} MB in total."
        return jsonify(error=message), 413

    @app.get("/report")
    def report_page() -> str:
        rows = [{"name": name, **test_report["per_class"][name]} for name in class_names]
        comparison = []
        for entry in web_cfg["compare_runs"]:
            metrics = read_json(outputs_dir / entry["run"] / "test_metrics.json")
            scores = metrics.get(tta_key, metrics.get("majority"))
            comparison.append(
                {
                    "label": entry["label"],
                    "macro_f1": scores["macro_f1"],
                    "final": entry["run"] == run_dir.name,
                }
            )
        weakest = sorted(rows, key=lambda r: r["f1"])[:3]
        return render_template(
            "report.html",
            rows=rows,
            comparison=comparison,
            weakest=weakest,
            test_accuracy=test_report["accuracy"],
            test_macro_f1=test_report["macro_f1"],
            unseen_accuracy=None if unseen_report is None else unseen_report["accuracy"],
        )

    return app
