"""Records the experiments and the released models in MLflow.

    python -m potato_leaf.track           bring MLflow up to date, then check it
    python -m potato_leaf.track --check   only check that MLflow and the registry agree

MLflow shows what the pipeline and the registry have decided and decides nothing itself. Every recipe is
one run, with its settings, its photographs, its measurements and the evidence that release decisions use.
Every released model is a version of the registered model `potato-leaf`, attached to the run of its recipe,
and the alias `served` points to the model that the registry serves. The command can be repeated at any
time. MLFLOW_TRACKING_URI selects a server. docs/tracking.md has the details.
"""

import argparse
import io
import json
import os
import subprocess
import tempfile
from importlib.metadata import version as installed
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
os.environ.setdefault("MLFLOW_UV_AUTO_DETECT", "false")  # register() lists the exact packages

import mlflow
import pandas as pd
from mlflow.exceptions import MlflowException
from mlflow.models import ModelSignature
from mlflow.types import ColSpec, Schema

from . import CLASSES
from .classifiers import KINDS
from .config import EVIDENCE, MANIFEST, RESULTS, ROOT, fingerprint, load_params
from .data import load_manifest
from .predict import BundleError, checksum, drawn_leaf, read_bundle
from .recipes import recipes
from .release import Evidence, Refused, Registry, views
from .scope import LABORATORY

NAME = "potato-leaf"
SERVED = "served"
PACKAGES = ("mlflow", "numpy", "onnxruntime", "pandas", "pillow", "pyyaml", "scipy")
SIGNATURE = ModelSignature(
    inputs=Schema([ColSpec("binary", "image")]),
    outputs=Schema(
        [ColSpec("double", c) for c in CLASSES]
        + [ColSpec("string", "label", required=False), ColSpec("double", "familiarity"), ColSpec("boolean", "familiar")]
        + [ColSpec("double", "familiarity_bound"), ColSpec("boolean", "answered"), ColSpec("string", "model")]
        + [ColSpec("string", f"label_{kind}", required=False) for kind in KINDS]
    ),
)


def code_version():
    """The commit, with a mark when the files differ from it."""
    git = ["git", "-C", str(ROOT)]
    head = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True)
    changed = subprocess.run([*git, "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
    return head.stdout.strip() + (" with changes" if changed else "") if head.returncode == 0 else "unknown"


def key(evidence):
    """Identifies one measurement of one recipe, so that repeating the command adds nothing."""
    return fingerprint([evidence.recipe, evidence.protocol, evidence.scores.round(6).tolist()])


def find_run(experiment, evidence):
    found = mlflow.search_runs(
        [experiment],
        f"tags.evidence = '{key(evidence)}' and attributes.status = 'FINISHED'",
        output_format="list",
    )
    return found[0].info.run_id if found else None


def record(experiment, name, evidence, settings, intervals=None):
    """One run for one measured recipe. Returns the run that is there when it was recorded before."""
    if run := find_run(experiment, evidence):
        return run
    tags = {"recipe": evidence.recipe, "protocol": evidence.protocol, "code": code_version(), "evidence": key(evidence)}
    with (
        mlflow.start_run(experiment_id=experiment, run_name=name, tags=tags) as run,
        tempfile.TemporaryDirectory() as t,
    ):
        data = load_params()["data"]
        photographs = mlflow.data.from_pandas(
            load_manifest(),
            source=f"{data['source']}/tree/{data['commit']}",
            targets="label",
            name="plantvillage-potato",
            digest=checksum(MANIFEST)[:16],
        )
        mlflow.log_input(photographs, context="leaf-grouped cross-validation")
        mlflow.log_params(settings)
        # the quantities of the release rules, and their 95% intervals where they were measured
        metrics = {quantity.replace(", ", "/"): float(scores.mean()) for quantity, scores in views(evidence)}
        for condition, measured in (intervals or {}).items():
            for quantity, entry in measured.items():
                metrics |= {f"intervals/{condition}/{quantity}/{end}": entry[end] for end in ("low", "high")}
        mlflow.log_metrics(metrics)
        evidence.save(Path(t) / "evidence.npz")
        mlflow.log_artifact(Path(t) / "evidence.npz")
    return run.info.run_id


def register(client, experiment, registry, model):
    """Add a released model as a new version, attached to the run of the evidence that released it."""
    evidence, info = registry.evidence(model), read_bundle(registry.bundle(model))
    settings = {"input": "network", "classifier": info["classifier"], "versions": info["training_versions"]}
    run = record(experiment, f"recipe of {model}", evidence, settings | info["settings"][info["classifier"]])
    example = io.BytesIO()
    drawn_leaf().save(example, "PNG")
    with mlflow.start_run(run_id=run):
        logged = mlflow.pyfunc.log_model(
            name=model,
            python_model=str(Path(__file__).with_name("mlflow_model.py")),
            artifacts={"bundle": str(registry.bundle(model))},
            code_paths=[str(Path(__file__).parent)],
            pip_requirements=[f"{package}=={installed(package)}" for package in PACKAGES],
            signature=SIGNATURE,
            input_example=pd.DataFrame({"image": [example.getvalue()]}),
        )
    tags = {"model": model, "recipe": info["recipe"], "licence": info["licence"]}
    return client.create_model_version(NAME, logged.model_uri, run, tags=tags, model_id=logged.model_id)


def versions(client):
    return {v.tags["model"]: v for v in client.search_model_versions(f"name = '{NAME}'") if "model" in v.tags}


def experiment_id():
    found = mlflow.get_experiment_by_name(NAME)
    return found.experiment_id if found else mlflow.create_experiment(NAME)


def sync(registry):
    """Bring MLflow to the state that the history of the registry describes."""
    client, params, experiment = mlflow.MlflowClient(), load_params(), experiment_id()
    evaluation = json.loads((RESULTS / "evaluation.json").read_text(encoding="utf-8"))["models"]
    for file, recipe in recipes(params).items():
        evidence = Evidence.load(EVIDENCE / f"{file}.npz")
        if evidence.recipe != recipe.identity:
            raise Refused(f"The evidence of {file} was measured with other settings. Run `dvc repro` first.")
        settings = {"input": recipe.source, "classifier": recipe.classifier, "versions": list(recipe.versions)}
        settings |= recipe.settings[recipe.classifier]
        record(experiment, recipe.name, evidence, settings, evaluation[recipe.name])
    with registry.lock():
        check_history(client, registry)
        state = registry.state()
        released = {model: "withdrawn" for model, scope in state.withdrawn if scope == LABORATORY}
        released |= {model: "earlier" for model, _ in state.earlier} | {state.served: "served"}
        try:
            client.get_registered_model(NAME)
        except MlflowException:
            client.create_registered_model(NAME, description="Potato leaf classifier. See docs/model_card.md.")
        there = versions(client)
        for model in dict.fromkeys(e["model"] for e in registry.events() if e["action"] == "release"):
            version = there.get(model) or register(client, experiment, registry, model)
            client.set_model_version_tag(NAME, version.version, "state", released[model])
            if model == state.served:
                client.set_registered_model_alias(NAME, SERVED, version.version)
                client.set_model_version_tag(NAME, version.version, "scope", state.scope)
        if events := registry.events():
            client.set_registered_model_tag(NAME, "history", events[-1]["sum"])


def check_history(client, registry):
    """Refuse a history that has lost decisions which MLflow has already seen.

    MLflow keeps the checksum of the last line that it was shown. This copy lies outside the registry, so
    cutting lines off the history is noticed even if somebody also replaced the registry's own checkpoint.
    """
    sums = [""] + [event["sum"] for event in registry.events()]
    try:
        seen = client.get_registered_model(NAME).tags.get("history", "")
    except MlflowException:
        return
    if seen not in sums:
        raise Refused("The history has lost decisions that MLflow has a record of.")


def check(registry):
    """Refuse when MLflow and the registry name different models or hold different files."""
    client, served = mlflow.MlflowClient(), registry.state().served
    check_history(client, registry)
    try:
        alias = client.get_model_version_by_alias(NAME, SERVED)
    except MlflowException as error:
        if served is None:
            return None
        raise Refused(f"MLflow has no served model, and the registry serves {served}.") from error
    if alias.tags.get("model") != served:
        raise Refused(f"MLflow names {alias.tags.get('model')} as served, and the registry serves {served}.")
    with tempfile.TemporaryDirectory() as folder:
        folder = mlflow.artifacts.download_artifacts(f"models:/{NAME}/{alias.version}", dst_path=folder)
        stored, ours = read_bundle(Path(folder) / "artifacts" / served), read_bundle(registry.bundle(served))
    if stored != ours:
        raise Refused(f"The copy of model {served} in MLflow differs from the one in the registry.")
    return alias


def main(argv=None):
    parser = argparse.ArgumentParser(description="Record experiments and released models in MLflow.")
    parser.add_argument("--check", action="store_true", help="only compare MLflow with the registry")
    args = parser.parse_args(argv)
    if "MLFLOW_TRACKING_URI" not in os.environ:
        mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    registry = Registry()
    try:
        if not args.check:
            sync(registry)
        alias = check(registry)
    except (Refused, BundleError, MlflowException, OSError) as error:
        print(f"not in order: {error}")
        return 2
    served = f"version {alias.version}, model {alias.tags['model']}" if alias else "none"
    print(f"{mlflow.get_tracking_uri()} agrees with the registry | served: {served}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
