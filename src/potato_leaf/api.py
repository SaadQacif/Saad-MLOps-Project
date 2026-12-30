"""Prediction service.

POST /predict   one photograph in the form field "image"
GET  /health    the service is up and which model it serves
GET  /metrics   counts and latency for Prometheus
"""

import json
import os
import threading
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from flask import Flask, jsonify, request
from PIL import Image, UnidentifiedImageError
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram, generate_latest

from .config import ROOT
from .predict import Predictor

MAX_BYTES = 15 * 1024 * 1024
Image.MAX_IMAGE_PIXELS = 60_000_000


def create_app(predictor=None, log=None):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_BYTES
    predictor = predictor or Predictor()
    log = Path(log or os.environ.get("POTATO_LEAF_LOG", ROOT / "predictions.jsonl"))
    lock = threading.Lock()
    registry = CollectorRegistry()
    predictions = Counter("predictions", "Predictions served", ["label", "familiar"], registry=registry)
    rejected = Counter("rejected_uploads", "Uploads that were not a readable photograph", registry=registry)
    seconds = Histogram("prediction_seconds", "Time to answer one photograph", registry=registry)

    @app.post("/predict")
    def predict():
        upload = request.files.get("image")
        if upload is None:
            rejected.inc()
            return jsonify(error='Send one photograph in the form field "image".'), 400
        start = time.perf_counter()
        try:
            with Image.open(upload.stream) as image:
                image.load()
                result = asdict(predictor([image])[0])
        except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError):
            rejected.inc()
            return jsonify(error="The file is not a readable photograph."), 400
        seconds.observe(time.perf_counter() - start)
        predictions.labels(result["label"], str(result["familiar"]).lower()).inc()
        # The log keeps the answer and never the photograph.
        record = {"time": datetime.now(UTC).isoformat(timespec="seconds"), **result}
        with lock, log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        return jsonify(result)

    @app.get("/health")
    def health():
        return jsonify(status="ok", model=predictor.version, classes=predictor.classes)

    @app.get("/metrics")
    def metrics():
        return generate_latest(registry), 200, {"Content-Type": CONTENT_TYPE_LATEST}

    @app.errorhandler(413)
    def too_large(_):
        return jsonify(error=f"The file is larger than {MAX_BYTES // 2**20} MB."), 413

    return app
