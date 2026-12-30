"""Record the released model, its settings and its results in MLflow."""

import json

import mlflow

from .config import BUNDLE, RESULTS, load_params


def flat(tree, prefix=""):
    for key, value in tree.items():
        name = f"{prefix}{key}".replace(",", "").replace(" ", "_")
        if isinstance(value, dict):
            yield from flat(value, f"{name}.")
        else:
            yield name, value


def main():
    info = json.loads((BUNDLE / "bundle.json").read_text(encoding="utf-8"))
    results = json.loads((RESULTS / "evaluation.json").read_text(encoding="utf-8"))
    mlflow.set_experiment("potato-leaf")
    with mlflow.start_run(run_name=info["version"]):
        mlflow.log_params(dict(flat(load_params())))
        mlflow.log_metrics({k: v for k, v in flat(results) if isinstance(v, int | float)})
        mlflow.set_tags({"model": info["version"], "data": info["data"]["commit"]})
        mlflow.log_artifacts(str(BUNDLE), "bundle")
        mlflow.log_artifacts(str(RESULTS), "results")
    print(f"Logged model {info['version']} to {mlflow.get_tracking_uri()}")


if __name__ == "__main__":
    main()
