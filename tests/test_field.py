"""Releases for the field: what the registry measures itself, and every way round it that should fail.

The models here are small but complete bundles. Their network returns the mean colour of a photograph, and the
photographs are coloured squares, so that the registry, the evaluation and the service run as they do in production.
"""

import csv
import hashlib
import io
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml
from PIL import Image
from test_release import RULES, evidence, version

from potato_leaf import CLASSES, release
from potato_leaf.api import create_app
from potato_leaf.backbone import Embedder
from potato_leaf.classifiers import Linear
from potato_leaf.config import MANIFEST, ROOT, fingerprint, load_params
from potato_leaf.images import preprocess
from potato_leaf.novelty import fit_novelty
from potato_leaf.predict import FILES, BundleError, Predictor, checksum, drawn_leaf, identity
from potato_leaf.release import Refused, Registry, main
from potato_leaf.shift import deployment, measure, summarise
from potato_leaf.shift.experiment import Data
from potato_leaf.shift.gate import PARTITIONS, External
from potato_leaf.shift.measure import Field
from potato_leaf.shift.models import BASELINE, Cell, train

COLORS = np.array([(170, 100, 40), (60, 60, 90), (60, 170, 50)])  # early blight, late blight, healthy
STRANGE = (20, 20, 250)
COST = {"latency_ms": 20.0, "memory_mb": 200}


def photograph(color, rng):
    pixels = np.clip(color + rng.normal(0, 4, 3) + rng.normal(0, 8, (40, 48, 3)), 0, 255).astype(np.uint8)
    data = io.BytesIO()
    Image.fromarray(pixels).save(data, "JPEG", quality=95)
    return data.getvalue()


def network(path):
    """A network whose output is the mean of each channel."""
    from onnx import TensorProto, helper, save

    shape = ["n", 3, 224, 224]
    graph = helper.make_graph(
        [
            helper.make_node("GlobalAveragePool", ["image"], ["pooled"]),
            helper.make_node("Flatten", ["pooled"], ["embedding"]),
        ],
        "mean",
        [helper.make_tensor_value_info("image", TensorProto.FLOAT, shape)],
        [helper.make_tensor_value_info("embedding", TensorProto.FLOAT, ["n", 3])],
    )
    save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8), path)


class Farm:
    """Field photographs in groups of two, their manifest, and bundles of chosen quality."""

    def __init__(self, folder):
        rng, self.folder, rows = np.random.default_rng(0), folder, []
        (folder / "photographs").mkdir()
        for partition, groups in zip(PARTITIONS, (5, 30, 30), strict=True):
            for label in range(3):
                for group in range(groups):
                    for _ in range(2):
                        content = photograph(COLORS[label], rng)
                        name = hashlib.sha256(content).hexdigest()
                        (folder / "photographs" / f"{name}.jpg").write_bytes(content)
                        rows.append((name, CLASSES[label], f"{partition} {label} {group}", partition))
        with open(folder / "targets.csv", "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([("sha256", "label", "group", "partition"), *rows])
        params = yaml.safe_load((ROOT / "research/params.yaml").read_text(encoding="utf-8"))
        limits = params["promotion"] | {"group": 2, "timed": 4, "latency_ms": 2000, "class_loss": 0.2}
        (folder / "params.yaml").write_text(yaml.safe_dump({"promotion": limits}))
        self.field = Field(folder / "photographs", folder / "targets.csv", folder / "params.yaml")
        network(folder / "backbone.onnx")
        self.embedder = Embedder(folder / "backbone.onnx")
        self.leaves = np.repeat(np.arange(200), 2)
        self.known = np.stack([self.embed(photograph(COLORS[leaf % 3], rng)) for leaf in self.leaves])

    def embed(self, content):
        return self.embedder(preprocess(Image.open(io.BytesIO(content)))[None])[0]

    def bundle(self, name, confuse=None):
        """A model that is right on every photograph, or takes one class for another."""
        folder = self.folder / f"bundle-{name}"
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir()
        shutil.copy(self.folder / "backbone.onnx", folder)
        centres = np.stack([self.known[self.leaves % 3 == c].mean(axis=0) for c in range(3)])
        if confuse is not None:
            first, second = confuse
            centres[second], centres[first] = centres[first].copy(), 100 * np.ones(3)
        model = Linear(np.zeros(3), np.ones(3), 20 * centres.T, -10 * (centres**2).sum(axis=1))
        model.save(folder / "classifier.npz")
        setting = {"neighbours": 5, "confidence": 0.95}
        fit_novelty(self.known, self.leaves, setting, 0).save(folder / "novelty.npz")
        info = {"recipe": "r", "others": {}, "classes": CLASSES, "false_alarm": 0.01, "name": name}
        info |= {"manifest_sha256": checksum(MANIFEST), "sha256": {f: checksum(folder / f) for f in FILES}}
        info["test_card"] = model.probabilities(self.embedder(preprocess(drawn_leaf())[None]))[0].tolist()
        (folder / "bundle.json").write_text(json.dumps({"version": identity(info), **info}))
        return folder


@pytest.fixture(scope="module")
def farm(tmp_path_factory):
    return Farm(tmp_path_factory.mktemp("farm"))


def registry_of(farm, folder):
    return Registry(folder / "registry", folder / ".env", targets=farm.field.manifest, limits=farm.field.params)


@pytest.fixture
def registry(farm, tmp_path, monkeypatch):
    """A registry whose timing of the service is replaced, since each one starts a process of its own."""
    monkeypatch.setattr(measure, "service_cost", lambda *_: COST)
    return registry_of(farm, tmp_path)


def service(registry, scope="field", **more):
    model = registry.state().served
    return Predictor(registry.bundle(model), 1, scope, **({"record": registry.clearance} | more))


def append(registry, event):
    """What somebody with access to the files can write: a line with fitting checksums, and a fitting checkpoint."""
    events = registry.events()
    event = {"time": "2027-01-01T00:00:00+00:00", "failed": [], **event, "before": events[-1]["sum"]}
    line = json.dumps(event | {"sum": fingerprint(event)}) + "\n"
    registry.history.write_text(registry.history.read_text() + line)
    registry.mark(registry.chain())


# Releases ---------------------------------------------------------------------------------------


def test_a_better_model_is_released_for_the_field_and_the_service_applies_its_threshold(farm, tmp_path):
    """Nothing is replaced here: the registry also times the complete service in a process of its own."""
    registry = registry_of(farm, tmp_path)
    weak, good = farm.bundle("weak", confuse=(0, 1)), farm.bundle("good")
    assert registry.propose(weak, evidence(0.965), RULES).release
    assert registry.pointer.read_text() == f"MODEL={version(weak)}\nSCOPE=laboratory\n"
    decision = registry.propose(good, evidence(0.985), RULES, farm.field.photographs)
    assert decision.failed == [] and len(decision.checks) == 9
    state, event = registry.state(), registry.events()[-1]
    assert (state.served, state.scope) == (version(good), "field")
    assert registry.pointer.read_text() == f"MODEL={version(good)}\nSCOPE=field\n"

    found = External.load(registry.folder / "evidence", event["external"]["evidence"])
    assert found.bundle == checksum(registry.bundle(version(good)) / "bundle.json") == event["bundle"]
    assert found.manifest == checksum(farm.field.manifest) and found.rules == farm.field.rules
    assert found.cost["photographs"] == 4 and set(found.cost["parts_ms"]) >= {"decoding", "network", "novelty test"}
    predictor = service(registry)
    assert predictor.threshold == event["external"]["threshold"] > 1 / 3
    http = create_app(predictor, tmp_path / "log.jsonl").test_client()
    assert http.get("/health").get_json()["scope"] == "field"
    rng, answers = np.random.default_rng(1), []
    for color in (COLORS[0], STRANGE):
        form = {"image": (io.BytesIO(photograph(color, rng)), "x.jpg")}
        answers.append(http.post("/predict", data=form).get_json())
    assert [a["answered"] for a in answers] == [True, False]
    predictor.threshold = 1.1  # a familiar photograph below the threshold
    form = {"image": (io.BytesIO(photograph(COLORS[0], rng)), "x.jpg")}
    unsure = http.post("/predict", data=form).get_json()
    assert unsure["familiar"] and not unsure["answered"]
    text = http.get("/metrics").get_data(as_text=True)
    assert 'withheld_total{reason="unfamiliar"} 1.0' in text and 'withheld_total{reason="unsure"} 1.0' in text


def test_the_served_model_can_be_extended_to_the_field_and_loses_the_scope_again(farm, registry):
    good, other = farm.bundle("good"), farm.bundle("other")
    registry.propose(good, evidence(0.965), RULES)
    decision = registry.propose(
        good, evidence(0.5), RULES, farm.field.photographs
    )  # the stored laboratory evidence counts
    assert decision.release and len(decision.checks) == 4
    assert registry.state().scope == "field"
    with pytest.raises(Refused, match="already served"):
        registry.propose(good, evidence(0.965), RULES, farm.field.photographs)
    with pytest.raises(Refused, match="for the field is served"):
        registry.propose(other, evidence(0.985), RULES)
    assert registry.rollback("test") == version(good)
    assert registry.state().scope == "laboratory"
    assert registry.pointer.read_text() == f"MODEL={version(good)}\nSCOPE=laboratory\n"
    with pytest.raises(BundleError, match="has not released"):
        service(registry)
    with pytest.raises(Refused, match="withdrawn"):
        registry.propose(good, evidence(0.965), RULES, farm.field.photographs)
    assert registry.propose(other, evidence(0.985), RULES).release


def test_a_model_that_fails_in_the_field_keeps_the_laboratory_model_in_service(farm, registry):
    good, bad = farm.bundle("good"), farm.bundle("bad", confuse=(1, 2))
    registry.propose(good, evidence(0.965), RULES)
    decision = registry.propose(bad, evidence(0.985), RULES, farm.field.photographs)
    assert {"external accuracy: higher", "selective risk: at most 10%"} <= set(decision.failed)
    assert not registry.propose(
        bad, evidence(0.9), RULES, farm.field.photographs
    ).release  # fails in the laboratory already
    first, second = registry.events()[-2:]
    assert (first["action"], first["scope"], first["external"]["proposal"]) == ("reject", "field", 1)
    assert second["scope"] == "field" and "external" not in second
    assert registry.state().served == version(good)
    assert registry.propose(good, evidence(0.965), RULES, farm.field.photographs).release
    assert registry.events()[-1]["external"]["proposal"] == 2  # the same test partition needs more evidence


# Ways round -------------------------------------------------------------------------------------


def test_photographs_that_are_missing_or_exchanged_stop_the_release(farm, registry, tmp_path):
    good = farm.bundle("good")
    registry.propose(good, evidence(0.965), RULES)
    before = registry.history.read_bytes()
    copies = tmp_path / "copies"
    shutil.copytree(farm.field.photographs, copies)
    first, second = sorted(copies.iterdir())[:2]
    first.write_bytes(second.read_bytes())
    for reason in ("checksum of the manifest", "cannot be read"):
        with pytest.raises(Refused, match=reason):
            registry.propose(good, None, RULES, copies)
        first.unlink(missing_ok=True)
    assert registry.history.read_bytes() == before and registry.state().scope == "laboratory"


def test_a_service_for_the_field_refuses_every_other_record(farm, registry, tmp_path):
    good, other = farm.bundle("good"), farm.bundle("other")
    registry.propose(good, evidence(0.965), RULES)
    with pytest.raises(BundleError, match="has not released"):
        service(registry)  # released for the laboratory only
    with pytest.raises(BundleError, match="can be read"):
        service(registry, record=tmp_path / "missing.json")
    with pytest.raises(BundleError, match="not one of"):
        service(registry, scope="everywhere")
    registry.propose(good, None, RULES, farm.field.photographs)
    assert service(registry).threshold > 0
    with pytest.raises(BundleError, match="has not released"):
        Predictor(other, 1, "field", registry.clearance)  # the record of another model
    event = json.loads(registry.clearance.read_text())
    for change in ({"external": event["external"] | {"threshold": 0.01}}, {"failed": ["coverage"]}, {"bundle": "0"}):
        record = tmp_path / "edited.json"
        record.write_text(json.dumps(event | change))
        with pytest.raises(BundleError, match="has not released"):
            service(registry, record=record)


def test_the_scope_of_the_environment_is_checked_as_well(farm, registry, monkeypatch):
    registry.propose(farm.bundle("good"), evidence(0.965), RULES)
    monkeypatch.setenv("POTATO_LEAF_SCOPE", "field")
    with pytest.raises(BundleError, match="has not released"):
        service(registry, scope=None)
    monkeypatch.setenv("POTATO_LEAF_SCOPE", "laboratory")
    assert service(registry, scope=None).threshold == 0


def test_a_history_that_claims_a_release_for_the_field_is_refused(farm, registry):
    """The lines have fitting checksums, so only the evidence can give them away."""
    good, bad = farm.bundle("good"), farm.bundle("bad", confuse=(1, 2))
    registry.propose(good, evidence(0.965), RULES)
    lab, kept = registry.events()[-1], registry.history.read_text()
    claim = {"action": "release", "scope": "field", "model": version(good), "replaces": version(good)}
    claim |= {k: lab[k] for k in ("bundle", "evidence")}
    manifest = checksum(farm.field.manifest)

    def refused(event, reason):
        append(registry, event)
        with pytest.raises(Refused, match=reason):
            registry.point()
        assert json.loads(registry.clearance.read_text()).get("scope") is None
        registry.history.write_text(kept)
        registry.mark(registry.chain())

    refused(claim, "without evidence")
    invented = {"evidence": "0" * 64, "threshold": 0.5, "manifest": manifest, "proposal": 1, "compared_with": None}
    refused(claim | {"external": invented}, "cannot be read")

    # the evidence of a model that failed, and the one of another model that passed
    registry.propose(bad, evidence(0.985), RULES, farm.field.photographs)
    failed, kept = registry.events()[-1]["external"] | {"proposal": 2}, registry.history.read_text()
    assert failed["threshold"] is None
    target = registry.bundle(version(bad))
    shutil.copytree(bad, target)
    stolen = claim | {"model": version(bad), "bundle": checksum(target / "bundle.json")}
    refused(stolen | {"external": failed}, "does not support")
    refused(stolen | {"external": failed | {"threshold": 0.5}}, "does not support")
    good_evidence = measure.measure(good, farm.field)
    good_evidence.save(registry.folder / "evidence")
    other = {"evidence": good_evidence.identity, "threshold": 0.5, "manifest": manifest, "proposal": 2}
    refused(stolen | {"external": other | {"compared_with": failed["compared_with"]}}, "belongs to another model")
    refused(claim | {"external": other}, "does not support")  # right model, but not the threshold of its evidence


def test_a_release_without_its_comparison_or_with_a_wrong_count_is_refused(farm, registry):
    """A better model replaces a weak one. The record may not hide the comparison or the number of attempts."""
    weak, bad, good = farm.bundle("weak", confuse=(0, 1)), farm.bundle("bad", confuse=(1, 2)), farm.bundle("good")
    registry.propose(weak, evidence(0.965), RULES)
    registry.propose(bad, evidence(0.985), RULES, farm.field.photographs)
    kept = registry.history.read_text()
    assert registry.propose(good, evidence(0.985), RULES, farm.field.photographs).release
    event = {k: v for k, v in registry.events()[-1].items() if k not in ("before", "sum", "time")}
    assert event["external"]["proposal"] == 2
    good_alone = event["external"]["compared_with"]
    for change, reason in (
        ({"compared_with": None}, "without the comparison"),
        ({"proposal": 1}, "miscounts"),
        ({"compared_with": event["external"]["evidence"]}, "was compared with"),
    ):
        registry.history.write_text(kept)
        registry.mark(registry.chain())
        append(registry, event | {"external": event["external"] | change})
        with pytest.raises(Refused, match=reason):
            registry.point()
    registry.history.write_text(kept)
    registry.mark(registry.chain())
    append(registry, event | {"replaces": version(good)})
    with pytest.raises(Refused, match="was not served"):
        registry.state()
    assert External.load(registry.folder / "evidence", good_alone).model == version(weak)


def test_limits_that_become_stricter_end_a_release_for_the_field(farm, registry, tmp_path):
    good = farm.bundle("good")
    registry.propose(good, evidence(0.965), RULES)
    registry.propose(good, None, RULES, farm.field.photographs)
    limits = yaml.safe_load(farm.field.params.read_text())["promotion"]
    for change, accepted in (
        ({"risk": 0.2, "coverage": 0.4}, True),
        ({"risk": 0.05}, False),
        ({"coverage": 0.9}, False),
    ):
        registry.limits = tmp_path / "params.yaml"
        registry.limits.write_text(yaml.safe_dump({"promotion": limits | change}))
        if accepted:
            registry.point()
        else:
            with pytest.raises(Refused, match="easier limits than today"):
                registry.point()
    assert registry.rollback("stricter limits") == version(good) and registry.state().scope == "laboratory"


def test_evidence_and_manifest_cannot_be_changed_after_the_release(farm, registry):
    good = farm.bundle("good")
    registry.propose(good, evidence(0.965), RULES)
    registry.propose(good, None, RULES, farm.field.photographs)
    event, folder = registry.events()[-1], registry.folder / "evidence"
    for name in (f"{event['external']['evidence']}.npz", f"{event['external']['manifest']}.csv"):
        kept = (folder / name).read_bytes()
        middle = len(kept) // 2
        (folder / name).write_bytes(kept[:middle] + bytes([kept[middle] ^ 1]) + kept[middle + 1 :])
        with pytest.raises(Refused, match="changed|cannot be read"):
            registry.point()
        (folder / name).write_bytes(kept)
    registry.point()
    (registry.bundle(version(good)) / "classifier.npz").write_bytes(b"changed")
    with pytest.raises(BundleError, match="checksum"):
        service(registry)


def test_command_line(farm, tmp_path, monkeypatch, capsys):
    defaults = (tmp_path / "registry", tmp_path / ".env", MANIFEST, farm.field.manifest, farm.field.params)
    monkeypatch.setattr(release.Registry.__init__, "__defaults__", defaults)
    monkeypatch.setattr(measure, "service_cost", lambda *_: COST)
    evidence(0.965).save(tmp_path / "e.npz")
    propose = ["propose", "--bundle", str(farm.bundle("good")), "--evidence", str(tmp_path / "e.npz")]
    field = [*propose, "--scope", "field", "--photographs"]
    assert main(propose) == 0
    assert main([*field, str(tmp_path)]) == 2
    assert main([*field, str(Path(farm.field.photographs))]) == 0
    assert "scope field" in capsys.readouterr().out
    assert main(["status"]) == 0
    assert capsys.readouterr().out.strip().startswith("20") and main(["rollback", "--reason", "x"]) == 0


def test_the_bundles_of_the_study_answer_as_the_study_and_the_registry_decides(farm, tmp_path, monkeypatch):
    """The step `deployment` on the small farm: three bundles, their evidence, and the decision of the registry."""
    results = tmp_path / "results"
    (results / "parts").mkdir(parents=True)
    names = [p.stem for p in sorted(farm.field.photographs.iterdir())]
    with open(farm.field.manifest, encoding="utf-8") as f:
        rows = {r["sha256"]: r for r in csv.DictReader(f)}
    table = pd.DataFrame([rows[name] for name in names])
    manifest = pd.DataFrame({"leaf_id": farm.leaves, "label": np.array(CLASSES)[farm.leaves % 3]})
    target = np.stack([farm.embed((farm.field.photographs / f"{name}.jpg").read_bytes()) for name in names])
    versions = {f"source/{v}": farm.known for v in ("color", "segmented", "swapped", "camera", "photometric")}
    np.savez(tmp_path / "mobilenet.npz", **versions, target=target, plantdoc=target[:5])
    shutil.copy(farm.folder / "backbone.onnx", tmp_path / "mobilenet.onnx")
    cells = {"baseline": BASELINE, "final": Cell("mobilenet", "photometric")}
    data = Data(dict(np.load(tmp_path / "mobilenet.npz")), manifest, table)
    everything, settings = np.arange(len(manifest)), load_params()["classifiers"]
    parts = {}
    for cell in cells.values():
        predict = train(cell, data.source, data.labels, data.leaves, everything, None, settings)
        parts[f"{cell.name}/target"] = predict(data.target)
    np.savez(results / "parts/mobilenet.npz", **parts)

    for name, value in {
        "stored": lambda _: tmp_path / "mobilenet.npz",
        "load_manifest": lambda: manifest,
        "targets": lambda: table,
        "Stored": lambda: None,
        "focus": lambda _: cells,
        "RESULTS": results,
        "OUTPUT": results / "deployment.json",
        "KEPT": results / "evidence",
        "EVIDENCE": tmp_path,
        "BUNDLE": tmp_path / "served",
        "Field": lambda: farm.field,
    }.items():
        monkeypatch.setattr(deployment, name, value)
    monkeypatch.setattr(measure, "service_cost", lambda *_: COST)
    served = deployment.bundle(BASELINE, tmp_path / "served")
    evidence(0.965, recipe=served["recipe"]).save(tmp_path / "released.npz")
    deployment.main()

    found = json.loads((results / "deployment.json").read_text())
    assert found["registry"]["action"] == "release" and found["registry"]["scope"] == "field"
    assert found["registry"]["model"] == served["version"]
    for entry in found["bundles"].values():
        assert entry["against the study"]["other_class"] == 0
        assert entry["against the study"]["largest_difference"] < 1e-4
        External.load(results / "evidence", entry["evidence"])
    monkeypatch.setattr(summarise, "MEASURED", results)
    monkeypatch.setattr(summarise, "TARGETS", farm.field.manifest)
    stored, unknown = SimpleNamespace(targets=table), np.full(len(table), 0.001)
    again = summarise.promotion(farm.field.rules, stored, {"mobilenet": {"field/target": unknown}}, cells)
    assert again["alone"]["baseline"]["checks"] == found["registry"]["checks"]
    rejected = again["field reference"]["baseline"]
    assert not rejected["promoted"] and rejected["threshold"] is None, "a test that accepts nothing leaves no answers"
    assert not again["promoted"] and "external accuracy: higher" in {c["check"] for c in again["checks"]}


def test_constant_features_do_not_change_a_widened_classifier():
    rng = np.random.default_rng(0)
    x, varies = rng.normal(size=(20, 5)), np.array([True, False, True, True, False])
    model = Linear(rng.normal(size=3), np.ones(3), rng.normal(size=(3, 3)), np.zeros(3))
    wide = deployment.widened(model, varies)
    np.testing.assert_allclose(wide.probabilities(x), model.probabilities(x[:, varies]))
