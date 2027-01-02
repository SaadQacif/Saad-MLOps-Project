"""Prediction service.

POST /predict       one photograph in the form field "image"
POST /diagnostics   the same, with the outputs that a withheld diagnosis conceals, if POTATO_LEAF_DIAGNOSTICS=1
GET  /health        the service is up and which model it serves
GET  /metrics       counts, latency, the change monitor and the disagreement between classifiers, for Prometheus

An answer without a diagnosis states the reason in `withheld` and holds neither a class nor a probability. The log is
written for the operator, who needs the outputs to measure the accuracy later, so it holds them in every case.

Settings come from the environment. POTATO_LEAF_LOG is the file that receives one line per answer,
or "-" for the standard output. POTATO_LEAF_TOKEN, when set, has to be sent as a bearer token with
every photograph. POTATO_LEAF_SLOTS is the number of photographs handled at the same time, and
POTATO_LEAF_THREADS the number of processor threads for each of them. POTATO_LEAF_ADMIN_PORT opens a
second port, which offers /health and /metrics and nothing else, and still answers when the first one is
full. The first port then has no /metrics. POTATO_LEAF_UPLOAD_SECONDS limits the time for one request
(see `server`). POTATO_LEAF_SCOPE
is `laboratory` or `field`. In the second case the service starts only with a model that the registry
has released for photographs from farms, and it applies the abstention threshold of that release.
"""

import hmac
import json
import os
import sys
import threading
import time
import uuid
from dataclasses import asdict
from datetime import UTC, datetime

from flask import Flask, jsonify, request
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    ProcessCollector,
    generate_latest,
)

from .bets import Watch
from .config import ROOT, load_params
from .predict import PhotoError, Predictor, open_photo, public

MAX_BYTES = 15 * 1024 * 1024
WAIT = 1.0  # seconds that a photograph may wait for a thread and for a free slot together
STUCK = 30.0  # seconds after which a photograph in work means that the service hangs
BUCKETS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5)


class Metrics:
    def __init__(self, version, others, scope):
        self.registry = CollectorRegistry()
        ProcessCollector(registry=self.registry)
        common = {"namespace": "potato_leaf", "registry": self.registry}
        self.answers = Counter("answers", "Photographs answered", ["label", "familiar"], **common)
        self.refused = Counter("refused", "Requests refused, by reason", ["reason"], **common)
        self.failures = Counter("failures", "Errors inside the service, by place", ["place"], **common)
        self.disagreements = Counter(
            "disagreements", "Photographs on which another classifier gives another label", ["classifier"], **common
        )
        self.seconds = Histogram("answer_seconds", "Time to answer", buckets=BUCKETS, **common)
        self.alarms = Counter("change_alarms", "Alarms that the photographs have changed", **common)
        self.evidence = Gauge("change_evidence", "Evidence of a change; an alarm is raised at 1", **common)
        self.withheld = Counter("withheld", "Photographs without a diagnosis, by reason", ["reason"], **common)
        Gauge("model_info", "The served model and its scope", ["version", "scope"], **common).labels(
            version, scope
        ).set(1)
        for reason in ("unfamiliar", "unsure"):
            self.withheld.labels(reason)
        for reason in ("photo", "size", "busy", "token"):
            self.refused.labels(reason)
        for kind in others:
            self.disagreements.labels(kind)
        for place in ("predict", "log"):
            self.failures.labels(place)


def create_app(predictor=None, log=None, token=None, slots=None, diagnostics=None):
    app = Flask(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = MAX_BYTES
    predictor = predictor or Predictor(threads=int(os.environ.get("POTATO_LEAF_THREADS", 1)))
    log = str(log or os.environ.get("POTATO_LEAF_LOG") or ROOT / "predictions.jsonl")
    token = token or os.environ.get("POTATO_LEAF_TOKEN")
    if diagnostics is None:
        diagnostics = os.environ.get("POTATO_LEAF_DIAGNOSTICS") == "1"
    free = threading.BoundedSemaphore(int(slots or os.environ.get("POTATO_LEAF_SLOTS", 2)))
    metrics, watch, lock = (
        Metrics(predictor.version, predictor.others, predictor.scope),
        Watch(load_params()["monitor"]["mean_run"]),
        threading.Lock(),
    )
    in_work = {}  # thread and the time at which it started on its photograph

    def refuse(reason, message, code, **headers):
        metrics.refused.labels(reason).inc()
        return jsonify(error=message), code, headers

    def record(outputs):
        """Update the monitor and write the log. The log holds the outputs and never the photograph."""
        line = json.dumps({"time": datetime.now(UTC).isoformat(timespec="milliseconds"), **outputs}) + "\n"
        with lock:
            if watch.add(outputs["familiarity_bound"])[0]:
                metrics.alarms.inc()
            metrics.evidence.set(watch.level[0])
            try:
                if log == "-":
                    sys.stdout.write(line)
                    sys.stdout.flush()
                else:
                    with open(log, "a", encoding="utf-8") as f:
                        f.write(line)
            except OSError:
                # An answer is worth more to the user than its log line, so the failure is counted.
                metrics.failures.labels("log").inc()

    def answer(show):
        """Answer one photograph. The monitor, the metrics and the log see the same in every case."""
        if token and not hmac.compare_digest(
            request.headers.get("Authorization", "").encode(), f"Bearer {token}".encode()
        ):
            return refuse("token", "Send the access token.", 401, **{"WWW-Authenticate": "Bearer"})
        start, busy = time.perf_counter(), ("busy", "The service is busy. Try again shortly.", 503)
        waited = request.environ.get("potato-leaf.waited", 0.0)  # set by server.Worker
        if waited > WAIT:
            return refuse(*busy, **{"Retry-After": "2"})
        upload = request.files.get("image")
        if upload is None:
            return refuse("photo", 'Send one photograph in the form field "image".', 400)
        if not free.acquire(timeout=WAIT - waited):
            return refuse(*busy, **{"Retry-After": "2"})
        in_work[threading.get_ident()] = time.monotonic()
        try:
            found = predictor([open_photo(upload.stream)])[0]
        except PhotoError as error:
            return refuse("photo", str(error), 400)
        finally:
            del in_work[threading.get_ident()]
            free.release()
        name = {"id": uuid.uuid4().hex}
        metrics.seconds.observe(time.perf_counter() - start)
        metrics.answers.labels(found.label if found.answered else "none", str(found.familiar).lower()).inc()
        if found.withheld:
            metrics.withheld.labels(found.withheld).inc()
        for kind, probabilities in found.others.items():
            if max(probabilities, key=probabilities.get) != found.label:
                metrics.disagreements.labels(kind).inc()
        record(name | asdict(found))
        return jsonify(name | show(found))

    @app.post("/predict")
    def predict():
        return answer(public)

    if diagnostics:

        @app.post("/diagnostics")
        def diagnose():
            return answer(lambda found: public(found) | {"diagnostics": asdict(found)})

    def health():
        stuck = any(time.monotonic() - start > STUCK for start in list(in_work.values()))
        status = "stuck" if stuck else "ok"
        about = {"model": predictor.version, "scope": predictor.scope, "classes": predictor.classes}
        return jsonify(status=status, **about), 503 if stuck else 200

    def show_metrics():
        return generate_latest(metrics.registry), 200, {"Content-Type": CONTENT_TYPE_LATEST}

    @app.errorhandler(413)
    def too_large(_):
        return refuse("size", f"The file is larger than {MAX_BYTES // 2**20} MB.", 413)

    @app.errorhandler(500)
    def broken(_):
        metrics.failures.labels("predict").inc()
        return jsonify(error="The service could not answer."), 500

    app.get("/health")(health)
    if port := os.environ.get("POTATO_LEAF_ADMIN_PORT"):
        from .server import AdminServer

        admin = Flask("admin", static_folder=None)
        admin.get("/health")(health)
        admin.get("/metrics")(show_metrics)
        AdminServer("0.0.0.0", int(port), admin).start()
    else:
        app.get("/metrics")(show_metrics)
    return app
