"""Record every cell of the study as a run in MLflow: python -m potato_leaf.shift.track.

The runs lie in an experiment of their own, beside the recipes of the baseline. A repeated call adds nothing, because
each run carries a fingerprint of its settings, its manifest and its results.
"""

import json
import os
from dataclasses import asdict

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")

import mlflow

from ..config import ROOT, fingerprint
from ..predict import checksum
from .collect import TARGETS
from .models import matrix
from .summarise import EXPLORATORY, RESULTS, SETS

NAME = "potato-leaf-domain-shift"
MEASURES = ("balanced_accuracy", "macro_f1", "log_loss", "brier", "calibration_error")


def measurements(results, source, cell):
    """The metrics of one cell under names that MLflow accepts."""
    found = {f"plantvillage.{k}.balanced_accuracy": v["value"] for k, v in source[cell.name].items()}
    for name in SETS + EXPLORATORY:
        entry = results[cell.name][name]
        found |= {f"{name.replace(', ', '_')}.{m}": entry[m] for m in MEASURES}
    return found


def main():
    if "MLFLOW_TRACKING_URI" not in os.environ:
        mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    experiment = mlflow.set_experiment(NAME).experiment_id
    results, source, networks = (
        json.loads((RESULTS / f"{n}.json").read_text(encoding="utf-8")) for n in ("matrix", "source", "networks")
    )
    known = {r.data.tags.get("fingerprint") for r in mlflow.MlflowClient().search_runs([experiment], max_results=1000)}
    added = 0
    for cell in matrix():
        features = networks[cell.network]["features"]["features"]
        tags = {"manifest": checksum(TARGETS), "features": features, "cell": cell.name}
        metrics = measurements(results, source, cell)
        tags["fingerprint"] = fingerprint([tags, metrics])
        if tags["fingerprint"] in known:
            continue
        with mlflow.start_run(run_name=cell.name, tags=tags):
            mlflow.log_params(asdict(cell))
            mlflow.log_metrics(metrics)
        added += 1
    print(f"{added} runs added to {NAME}")


if __name__ == "__main__":
    main()
