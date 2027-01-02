"""MLflow shows the same experiments and the same served model as the pipeline and the registry."""

import json

import numpy as np
import pandas as pd
import pytest

from potato_leaf.config import BUNDLE, EMBEDDINGS, EVIDENCE, RESULTS, load_params

track = pytest.importorskip("potato_leaf.track")
mlflow = track.mlflow

from potato_leaf.data import load_manifest, photo_path  # noqa: E402
from potato_leaf.predict import Predictor, open_photo  # noqa: E402
from potato_leaf.recipes import recipes  # noqa: E402
from potato_leaf.release import Evidence, Refused, Registry, decide  # noqa: E402
from potato_leaf.simulate import SECOND  # noqa: E402
from potato_leaf.train import build  # noqa: E402

pytestmark = [
    pytest.mark.artifacts,
    pytest.mark.skipif(not (EMBEDDINGS.exists() and EVIDENCE.exists()), reason="run `dvc repro` first"),
]


RUNS = len(recipes(load_params()))


@pytest.fixture(scope="module")
def life(tmp_path_factory):
    """The state of MLflow after each step in the life of a registry with two real models."""
    folder = tmp_path_factory.mktemp("track")
    mlflow.set_tracking_uri(f"sqlite:///{folder / 'mlflow.db'}")
    mlflow.create_experiment(track.NAME, artifact_location=(folder / "artifacts").as_uri())
    rules = load_params()["release"]
    rules["floor"] = dict.fromkeys(rules["floor"], 0.5)
    registry = Registry(folder / "registry", folder / ".env")
    first = build(folder / "first", "color_only")["version"]
    second = json.loads((BUNDLE / "bundle.json").read_text())["version"]
    client, seen = mlflow.MlflowClient(), []

    def look():
        versions = track.versions(client)
        alias = client.get_model_version_by_alias(track.NAME, track.SERVED)
        runs = mlflow.search_runs(experiment_names=[track.NAME], output_format="list")
        states = {model: version.tags["state"] for model, version in versions.items()}
        seen.append({"served": alias.tags["model"], "states": states, "runs": len(runs)})

    registry.propose(folder / "first", Evidence.load(EVIDENCE / "color_only.npz"), rules)
    track.sync(registry)
    look()
    registry.propose(BUNDLE, Evidence.load(EVIDENCE / "released.npz"), rules)
    with pytest.raises(Refused, match="the registry serves"):
        track.check(registry)
    for _ in range(2):  # the second time adds nothing
        track.sync(registry)
        track.check(registry)
        look()
    yield {"seen": seen, "first": first, "second": second, "registry": registry, "client": client, "look": look}
    mlflow.set_tracking_uri(None)


def test_the_served_model_follows_the_registry(life):
    first, second = life["first"], life["second"]
    assert life["seen"][0] == {"served": first, "states": {first: "served"}, "runs": RUNS}
    released = {"served": second, "states": {first: "earlier", second: "served"}, "runs": RUNS}
    assert life["seen"][1] == life["seen"][2] == released


def test_the_logged_model_answers_like_the_service(life):
    rows = list(load_manifest().sample(6, random_state=1).itertuples())
    photographs = [photo_path(row, "color") for row in rows]
    model = mlflow.pyfunc.load_model(f"models:/{track.NAME}@{track.SERVED}")
    table = model.predict(pd.DataFrame({"image": [p.read_bytes() for p in photographs]}))
    answers = Predictor()([open_photo(p) for p in photographs])
    given = np.array([a.answered for a in answers])
    assert given.sum() > 3
    expected = np.array([list(a.probabilities.values()) for a in answers])
    np.testing.assert_allclose(table[list(answers[0].probabilities)][given], expected[given])
    assert table[list(answers[0].probabilities)][~given].isna().all(axis=None) and table.label[~given].isna().all()
    np.testing.assert_allclose(table.familiarity, [a.familiarity for a in answers])
    assert table.label[given].tolist() == [a.label for a in answers if a.answered]
    assert set(table.model) == {life["second"]}
    for kind in answers[0].others:
        named = [max(a.others[kind], key=a.others[kind].get) for a in answers if a.answered]
        assert table[f"label_{kind}"][given].tolist() == named and table[f"label_{kind}"][~given].isna().all()


def test_a_decision_can_be_repeated_from_mlflow_alone(life, tmp_path):
    evaluation = json.loads((RESULTS / "evaluation.json").read_text())["models"]
    runs = {r.info.run_name: r for r in mlflow.search_runs(experiment_names=[track.NAME], output_format="list")}
    evidence = {}
    for file, recipe in recipes(load_params()).items():
        run, name = runs[recipe.name], recipe.name
        for condition, measured in evaluation[name].items():
            if f"accuracy/{condition}" in run.data.metrics:
                assert run.data.metrics[f"accuracy/{condition}"] == pytest.approx(
                    measured["accuracy"]["value"], abs=1e-3
                )
        assert run.data.params["classifier"] == recipe.classifier
        assert run.inputs.dataset_inputs[0].dataset.name == "plantvillage-potato"
        copy = mlflow.artifacts.download_artifacts(
            run_id=run.info.run_id, artifact_path="evidence.npz", dst_path=tmp_path
        )
        evidence[file] = Evidence.load(copy)
    rules = load_params()["release"]
    for decision in json.loads((RESULTS / "release.json").read_text())["decisions"]:
        outcome = decide(evidence[decision["new"]], evidence[decision["served"]], rules, SECOND)
        assert (outcome.release, outcome.failed) == (decision["release"], decision["failed"])


def test_evidence_of_other_settings_is_refused(life, monkeypatch):
    changed = load_params()
    changed["classifiers"]["linear"]["alpha"] = 7
    monkeypatch.setattr(track, "load_params", lambda: changed)
    with pytest.raises(Refused, match="other settings"):
        track.sync(life["registry"])


def test_a_moved_alias_and_a_rollback(life):
    """Runs last, because it changes the shared registry."""
    client, registry, first, second = (life[k] for k in ("client", "registry", "first", "second"))
    client.set_registered_model_alias(track.NAME, track.SERVED, track.versions(client)[first].version)
    with pytest.raises(Refused, match="the registry serves"):
        track.check(registry)
    track.sync(registry)
    assert track.check(registry).tags["model"] == second
    registry.rollback("test")
    track.sync(registry)
    assert track.check(registry).tags["model"] == first
    life["look"]()
    assert life["seen"][-1] == {"served": first, "states": {first: "served", second: "withdrawn"}, "runs": RUNS}
    # somebody cuts the last line off the history and writes a new checkpoint, but MLflow has seen that line
    lines = registry.history.read_text().splitlines(keepends=True)
    registry.history.write_text("".join(lines[:-1]))
    registry.mark(registry.chain())
    assert registry.state().served == second
    with pytest.raises(Refused, match="has lost decisions"):
        track.check(registry)
