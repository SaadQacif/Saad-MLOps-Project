"""Releases for the field: what the registry measures itself, and every way round it that should fail.

The models here are small but complete bundles. Their network returns the mean colour of a photograph, and the
photographs are coloured squares, so that the registry, the evaluation and the service run as they do in production.
"""

import csv
import hashlib
import io
import json
import shutil
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml
from PIL import Image
from test_release import RULES, evidence, version

from potato_leaf import CLASSES, release, signature
from potato_leaf.api import create_app
from potato_leaf.backbone import Embedder
from potato_leaf.classifiers import Linear
from potato_leaf.config import MANIFEST, ROOT, digest, load_params
from potato_leaf.images import preprocess
from potato_leaf.novelty import fit_novelty
from potato_leaf.predict import FILES, BundleError, Predictor, checksum, drawn_leaf, identity
from potato_leaf.release import Refused, Registry, main
from potato_leaf.shift import deployment, measure, review, summarise
from potato_leaf.shift.experiment import Data
from potato_leaf.shift.gate import PARTITIONS, External
from potato_leaf.shift.measure import Field
from potato_leaf.shift.models import BASELINE, Cell, train

COLORS = np.array([(170, 100, 40), (60, 60, 90), (60, 170, 50)])  # early blight, late blight, healthy
STRANGE = (20, 20, 250)
COST = {"latency_ms": 20.0, "memory_mb": 200}
# with 38 healthy leaves, a third proposal cannot prove a loss of less than 15 points
THIRD = RULES | {"loss": RULES["loss"] | {"recall, healthy": 0.2}}


SHOWN = 30  # photographs of each class that the experts see


def approver(folder, name):
    """A person with a new key, who is added to the list of approvers in this folder."""
    key = folder / f"key-{name}"
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "", "-f", str(key)], check=True)
    with open(folder / "approvers", "a", encoding="utf-8") as f:
        f.write(f'{name} namespaces="potato-leaf-registry" {key.with_suffix(".pub").read_text()}')
    return name, key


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


def reviewed(listed, path, seed, experts=("a", "b", "c"), answer=lambda label, expert, i: label, **more):
    """The review of a manifest. `answer` decides what an expert says to the i-th photograph that was shown."""
    asked = review.drawn([r for r in review.read(listed) if r["partition"] == "test"], SHOWN, seed)
    found = {"manifest": checksum(listed), "approved_by": "S. Qacif", "date": "2027-01-01"}
    found["experts"] = {e: {r["sha256"]: answer(r["label"], e, i) for i, r in enumerate(asked)} for e in experts}
    path.write_text(json.dumps(found | more))
    return path


class Farm:
    """Field photographs in groups of two, two manifests with different test partitions, and bundles.

    The manifest `later` has the same photographs for the selection and calibration partitions and others for the test.
    """

    def __init__(self, folder):
        rng, self.folder, rows = np.random.default_rng(0), folder, []
        (folder / "photographs").mkdir()
        for partition, groups in zip((*PARTITIONS, "later"), (15, 40, 30, 30), strict=True):
            for label in range(3):
                for group in range(groups):
                    for _ in range(2):
                        content = photograph(COLORS[label], rng)
                        name = hashlib.sha256(content).hexdigest()
                        (folder / "photographs" / f"{name}.jpg").write_bytes(content)
                        rows.append((name, CLASSES[label], f"{partition} {label} {group}", partition))
        for file, left_out in (("targets.csv", "later"), ("later.csv", "test")):
            with open(folder / file, "w", newline="", encoding="utf-8") as f:
                kept = [(*r[:3], "test" if r[3] == "later" else r[3]) for r in rows if r[3] != left_out]
                csv.writer(f).writerows([("sha256", "label", "group", "partition"), *kept])
        params = yaml.safe_load((ROOT / "research/params.yaml").read_text(encoding="utf-8"))
        limits = params["promotion"] | {"group": 2, "timed": 4, "latency_ms": 2000, "class_loss": 0.2}
        both = {"promotion": limits, "review": params["review"] | {"photographs": SHOWN}}
        (folder / "params.yaml").write_text(yaml.safe_dump(both))
        self.field = Field(folder / "photographs", folder / "targets.csv", folder / "params.yaml")
        self.later = folder / "later.csv"
        self.signer = approver(folder, "saad")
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

    def review(self, registry, listed, **answers):
        """Let the registry draw the photographs, unless it has done so, and write the review of the experts."""
        name, events = checksum(listed), registry.events()
        drawn = [e["seed"] for e in events if e["action"] == "sample" and e["manifest"] == name]
        return reviewed(listed, registry.folder / "r.json", *(drawn or [registry.sample(listed)]), **answers)

    def declare(self, registry, *bundles, manifest=None, **answers):
        manifest = manifest or self.field.manifest
        return registry.declare(bundles, manifest, self.review(registry, manifest, **answers))


@pytest.fixture(scope="module")
def farm(tmp_path_factory):
    return Farm(tmp_path_factory.mktemp("farm"))


def registry_of(farm, folder, examined=()):
    people = {"approvers": farm.folder / "approvers", "signer": farm.signer}
    return Registry(folder / "registry", folder / ".env", examined=examined, limits=farm.field.params, **people)


@pytest.fixture
def registry(farm, tmp_path, monkeypatch):
    """A registry whose timing of the service is replaced, since each one starts a process of its own."""
    monkeypatch.setattr(measure, "service_cost", lambda *_: COST)
    return registry_of(farm, tmp_path)


def service(registry, scope="field", **more):
    model = registry.state().served
    return Predictor(registry.bundle(model), 1, scope, **({"record": registry.clearance} | more))


def append(registry, event, signed=True):
    """What an approver can write by hand: a line with fitting checksums and a signature, and a fitting checkpoint."""
    events = registry.events()
    event = {k: v for k, v in event.items() if k not in ("signature", "approver")}
    event = {"time": events[-1]["time"], "failed": [], **event, "before": events[-1]["sum"]}
    event = registry.sign(event) if signed else event
    line = json.dumps(event | {"sum": digest(event)}) + "\n"
    registry.history.write_text(registry.history.read_text() + line)
    registry.mark(registry.chain())


# Declared candidates and reviewed labels --------------------------------------------------------


def test_only_declared_candidates_are_evaluated_and_each_of_them_once(farm, registry):
    good, bad, other = farm.bundle("good"), farm.bundle("bad", confuse=(1, 2)), farm.bundle("other")
    with pytest.raises(Refused, match="released for the laboratory first"):
        farm.declare(registry, good)
    registry.propose(good, evidence(0.965), RULES)
    with pytest.raises(Refused, match="not declared"):
        registry.propose(good, None, RULES, farm.field.photographs)
    for wrong in ((), (bad, bad)):
        with pytest.raises(Refused, match="rules do not allow"):
            farm.declare(registry, *wrong)
    farm.declare(registry, bad, good)
    kept = registry.history.read_bytes()
    with pytest.raises(Refused, match=f"{version(other)} was not declared"):
        registry.propose(other, evidence(0.995), RULES, farm.field.photographs)
    assert registry.history.read_bytes() == kept  # nothing was measured, so nothing was revealed
    assert not registry.propose(bad, evidence(0.985), RULES, farm.field.photographs).release
    with pytest.raises(Refused, match="already evaluated"):
        registry.propose(bad, evidence(0.995), RULES, farm.field.photographs)
    with pytest.raises(Refused, match="rules do not allow"):
        farm.declare(registry, other)  # the same photographs, after one result is known


def test_a_description_that_changed_after_the_declaration_is_refused(farm, registry):
    good = farm.bundle("good")
    registry.propose(farm.bundle("weak", confuse=(0, 1)), evidence(0.965), RULES)
    farm.declare(registry, good)
    info = json.loads((good / "bundle.json").read_text())
    (good / "bundle.json").write_text(json.dumps(info, indent=2))  # the same model and version, another file
    with pytest.raises(Refused, match="not the one that was declared"):
        registry.propose(good, evidence(0.985), RULES, farm.field.photographs)


def test_a_change_of_the_served_model_or_of_the_limits_ends_a_declaration(farm, registry, tmp_path):
    weak, good, third = farm.bundle("weak", confuse=(0, 1)), farm.bundle("good"), farm.bundle("third")
    registry.propose(weak, evidence(0.965), RULES)
    farm.declare(registry, third)
    assert registry.propose(good, evidence(0.985), RULES).release  # the candidates were to be compared with `weak`
    with pytest.raises(Refused, match="not declared"):
        registry.propose(third, evidence(0.995), RULES, farm.field.photographs)
    farm.declare(registry, good, manifest=farm.later)
    settings = yaml.safe_load(farm.field.params.read_text())
    registry.limits = tmp_path / "params.yaml"
    registry.limits.write_text(yaml.safe_dump(settings | {"promotion": settings["promotion"] | {"risk": 0.2}}))
    with pytest.raises(Refused, match="limits were changed"):
        registry.propose(good, None, RULES, farm.field.photographs)
    registry.limits = farm.field.params
    assert registry.propose(good, None, RULES, farm.field.photographs).release


def test_photographs_that_were_examined_cannot_support_a_release(farm, tmp_path, monkeypatch):
    monkeypatch.setattr(measure, "service_cost", lambda *_: COST)
    good, registry = farm.bundle("good"), registry_of(farm, tmp_path, examined=(farm.field.manifest,))
    registry.propose(good, evidence(0.965), RULES)
    with pytest.raises(Refused, match="180 photographs of the test partition were examined"):
        farm.declare(registry, good)
    farm.declare(registry, good, manifest=farm.later)
    assert registry.propose(good, None, RULES, farm.field.photographs).release
    registry.examined = (farm.field.manifest, farm.later)  # the results of a release may be studied afterwards
    registry.point()
    for name in registry.events()[1]["examined"]:
        (registry.folder / "evidence" / f"{name}.csv").write_text("sha256,label,group,partition\n")
    with pytest.raises(Refused, match="manifest of field photographs is missing or was changed"):
        registry.point()


def test_the_registry_of_the_repository_counts_the_photographs_of_the_study_as_examined(farm, tmp_path, monkeypatch):
    people = {"approvers": farm.folder / "approvers", "signer": farm.signer}
    registry = Registry(tmp_path / "registry", tmp_path / ".env", **people)
    registry.propose(farm.bundle("good"), evidence(0.965), RULES)
    with pytest.raises(Refused, match="642 photographs of the test partition were examined"):
        registry.sample(release.TARGETS)
    answers = reviewed(release.TARGETS, tmp_path / "review.json", 0)
    with pytest.raises(Refused, match="642 photographs of the test partition were examined"):
        registry.declare([farm.bundle("good")], release.TARGETS, answers)
    assert registry.state().plan is None and len(registry.events()) == 1


@pytest.mark.parametrize(
    "change, reason",
    [
        ({"experts": ("a", "b")}, "at least 3 experts"),
        ({"experts": ("a", "b", "B ")}, "at least 3 experts"),
        ({"approved_by": " "}, "names nobody"),
        ({"date": "soon"}, "not complete"),
        ({"manifest": "0" * 64}, "another manifest"),
        ({"answer": lambda label, expert, i: "blight" if i == 7 else label}, "permitted answer of a"),
    ],
)
def test_an_incomplete_review_changes_nothing(farm, registry, tmp_path, change, reason):
    good = farm.bundle("good")
    registry.propose(good, evidence(0.965), RULES)
    with pytest.raises(Refused, match=reason):
        registry.declare([good], farm.field.manifest, farm.review(registry, farm.field.manifest, **change))
    (tmp_path / "r.json").write_text("[]")
    with pytest.raises(Refused, match="does not hold the answers"):
        registry.declare([good], farm.field.manifest, tmp_path / "r.json")
    assert [e["action"] for e in registry.events()] == ["release", "sample"]
    assert farm.declare(registry, good).release


@pytest.mark.parametrize(
    "answer, failed",
    [
        (lambda label, expert, i: "cannot tell" if i % 4 == 0 and expert != "a" else label, {*CLASSES}),
        (lambda label, expert, i: "late_blight", {"early_blight", "healthy"}),
    ],
)
def test_the_first_complete_review_decides_about_the_labels(farm, registry, answer, failed):
    """Labels that the experts do not confirm close the manifest, so nobody can ask until they are confirmed."""
    good = farm.bundle("good")
    registry.propose(good, evidence(0.965), RULES)
    decision = farm.declare(registry, good, answer=answer)
    assert not decision.release and all("lower" in c for c in decision.checks)
    assert {next(c for c in CLASSES if c in name) for name in decision.failed} >= {*failed} - {"late_blight"}
    assert registry.events()[-1]["action"] == "decline" and registry.state().plan is None
    with pytest.raises(Refused, match="rules do not allow"):
        farm.declare(registry, good)
    with pytest.raises(Refused, match="a second time"):
        registry.sample(farm.field.manifest)
    with pytest.raises(Refused, match="not declared"):
        registry.propose(good, None, RULES, farm.field.photographs)


def test_a_few_doubtful_photographs_do_not_stop_the_declaration(farm, registry):
    """One expert may disagree everywhere, and two of 90 photographs may have no majority."""

    def answer(label, expert, i):
        return "other" if expert == "c" or (expert == "b" and i < 2) else label

    good = farm.bundle("good")
    registry.propose(good, evidence(0.965), RULES)
    assert farm.declare(registry, good, answer=answer).release
    assert registry.state().plan["candidates"][0]["model"] == version(good)


def test_the_registry_draws_the_photographs_after_the_manifest_is_fixed(farm, tmp_path):
    """Two registries draw other photographs from the same manifest, and a review without a draw is refused."""
    first, second = (registry_of(farm, tmp_path / name) for name in "ab")
    drawn = []
    for registry in (first, second):
        seed = registry.sample(farm.field.manifest)
        rows = [r for r in review.read(farm.field.manifest) if r["partition"] == "test"]
        drawn.append({r["sha256"] for r in review.drawn(rows, SHOWN, seed)})
    assert len(drawn[0]) == len(drawn[1]) == 3 * SHOWN and drawn[0] != drawn[1]
    first.propose(farm.bundle("good"), evidence(0.965), RULES)
    guessed = reviewed(farm.later, tmp_path / "r.json", 0)
    with pytest.raises(Refused, match="has not drawn"):
        first.declare([farm.bundle("good")], farm.later, guessed)


def test_every_collection_needs_its_own_confirmation(farm, tmp_path):
    """Right labels of one collection cannot make up for wrong ones of another, and every class has to be there."""
    rows, rng = [], np.random.default_rng(0)
    for collection, label, i in ((c, k, i) for c in "ab" for k in CLASSES for i in range(100)):
        rows.append((hashlib.sha256(rng.bytes(8)).hexdigest(), label, f"{collection}{label}{i}", "test", collection))
    listed, rules = tmp_path / "m.csv", load_params(farm.field.params)["review"]
    with open(listed, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([("sha256", "label", "group", "partition", "collection"), *rows])
    where = {r[0]: r[4] for r in rows}

    def decide(wrong, collections="ab"):
        path = reviewed(listed, tmp_path / "r.json", "s")
        found = json.loads(path.read_text())
        for answers in found["experts"].values():
            for i, name in enumerate(answers):
                if where[name] in wrong and i % 3 == 0:
                    answers[name] = "other"
        return review.check(found, listed, rules, "s")

    assert [c["passed"] for c in decide("")] == [True] * 6
    found = decide("b")
    assert [c["passed"] for c in found] == [True] * 3 + [False] * 3 and "late_blight, b" in found[5]["check"]
    assert all(c["passed"] for c in review.check(json.loads((tmp_path / "r.json").read_text()), listed, rules, "s")[:3])
    with open(listed, "w", newline="", encoding="utf-8") as f:
        kept = [r for r in rows if (r[1], r[4]) != ("healthy", "b")]
        csv.writer(f).writerows([("sha256", "label", "group", "partition", "collection"), *kept])
    with pytest.raises(Refused, match="no photograph of the class healthy b"):
        decide("")


# Signatures -------------------------------------------------------------------------------------


def test_every_decision_about_the_field_needs_the_signature_of_an_approver(farm, registry, tmp_path):
    good = farm.bundle("good")
    registry.propose(good, evidence(0.965), RULES)  # a release for the laboratory needs none
    other = approver(tmp_path, "saad")  # the name of an approver with another key
    for signer, reason in ((None, "needs the signature"), (other, "without authority"), (("eve", other[1]), "eve")):
        registry.signer = signer
        with pytest.raises(Refused, match=reason):
            registry.sample(farm.field.manifest)
    registry.signer = ("saad", tmp_path / "missing")
    with pytest.raises(Refused, match="cannot sign"):
        registry.sample(farm.field.manifest)
    assert len(registry.events()) == 1
    registry.signer = farm.signer
    farm.declare(registry, good)
    registry.propose(good, None, RULES, farm.field.photographs)
    registry.signer = None
    with pytest.raises(Refused, match="needs the signature"):
        registry.rollback("without a key")
    registry.signer = farm.signer
    registry.rollback("test")
    assert [e["action"] for e in registry.events() if "signature" in e] == ["sample", "declare", "release", "rollback"]


@pytest.mark.parametrize("zone", ["UTC", "Asia/Tokyo", "America/Lima"])
def test_a_key_is_valid_in_its_period_only_in_every_time_zone(tmp_path, monkeypatch, zone):
    """The file of approvers limits a key to two hours of universal time, whatever the zone of the computer is."""
    name, key = approver(tmp_path, "saad")
    file = tmp_path / "approvers"
    period = 'valid-after="20260601120000Z",valid-before="20260601140000Z"'
    file.write_text(file.read_text().replace("saad ", f"saad {period},", 1))
    monkeypatch.setenv("TZ", zone)
    time.tzset()
    signed = signature.sign("text", key)
    for moment in ("2026-06-01T13:00:00+00:00", "2026-06-01T22:00:00+09:00", "2026-06-01T08:00:00-05:00"):
        signature.verify("text", signed, name, file, moment)
    for moment in ("2026-06-01T11:00:00+00:00", "2026-06-01T15:00:00+00:00", "2026-06-01T13:00:00+09:00"):
        with pytest.raises(signature.Invalid, match="not a valid one of the approver saad"):
            signature.verify("text", signed, name, file, moment)
    monkeypatch.undo()
    time.tzset()


def test_a_line_about_the_field_without_a_valid_signature_is_refused(farm, registry, tmp_path):
    """Whoever can write all files can compute every checksum. Without the key of an approver that is not enough."""
    good = farm.bundle("good")
    registry.propose(good, evidence(0.965), RULES)
    farm.declare(registry, good)
    registry.propose(good, None, RULES, farm.field.photographs)
    events, kept = registry.events(), registry.history.read_text()

    def rewritten(change):
        """The history with one change and with fitting checksums in every line."""
        lines, before = [], ""
        for event in events:
            event = {k: v for k, v in event.items() if k != "sum"} | {"before": before}
            event = change(event)
            before = digest(event)
            lines.append(json.dumps(event | {"sum": before}) + "\n")
        registry.history.write_text("".join(lines))
        fresh = registry_of(farm, tmp_path)
        fresh.checkpoint.unlink()
        fresh.mark([json.loads(line) for line in lines])
        return fresh

    rewritten(lambda e: e).point()  # the same content
    for change in (
        lambda e: {k: v for k, v in e.items() if k != "signature"},
        lambda e: {k: v for k, v in e.items() if k != "approver"},
        lambda e: e | ({"approver": "eve"} if "approver" in e else {}),
        lambda e: e | ({"time": "2026-01-01T00:00:00+00:00"} if e["action"] == "sample" else {}),
        lambda e: e | ({"seed": "0" * 32} if e["action"] == "sample" else {}),
        lambda e: e | ({"failed": ["x"]} if e["action"] == "declare" else {}),
        lambda e: e | ({"signature": events[1]["signature"]} if e["action"] == "release" and "scope" in e else {}),
        lambda e: e | ({"time": "2026-01-01T00:00:00+00:00"} if e is not None and "scope" not in e else {}),
    ):
        with pytest.raises(Refused, match="without authority|older than the line before it"):
            rewritten(change).point()
    registry.history.write_text(kept)
    registry.mark([json.loads(line) for line in kept.splitlines()])
    registry.approvers = tmp_path / "approvers"
    registry.approvers.write_text("# nobody\n")  # an approver who is removed from the list loses all decisions
    with pytest.raises(Refused, match="without authority"):
        registry.point()


def test_decisions_are_dated_in_their_order_and_not_in_the_future(farm, registry):
    """Otherwise a person whose key has expired could sign with an earlier date, or prepare later decisions."""
    registry.propose(farm.bundle("good"), evidence(0.965), RULES)
    event = {k: v for k, v in registry.events()[0].items() if k not in ("before", "sum")} | {"action": "reject"}
    kept = registry.history.read_text()
    for moment, reason in (("2020-01-01T00:00:00+00:00", "older than"), ("2099-01-01T00:00:00+00:00", "in the future")):
        with pytest.raises(Refused, match=reason):
            append(registry, event | {"time": moment}, signed=False)
        registry.history.write_text(kept)
    append(registry, event, signed=False)
    assert len(registry.chain()) == 2


def test_a_key_that_expires_keeps_its_earlier_decisions(farm, registry, tmp_path):
    registry.propose(farm.bundle("good"), evidence(0.965), RULES)
    registry.sample(farm.field.manifest)
    listed = (farm.folder / "approvers").read_text()
    for until, accepted in (("20200101", False), ("20990101", True)):
        registry.approvers = tmp_path / "approvers"
        registry.approvers.write_text(listed.replace("namespaces=", f'valid-before="{until}",namespaces='))
        if accepted:
            registry.point()
        else:
            with pytest.raises(Refused, match="without authority"):
                registry.point()


def test_candidates_and_samples_are_numbered_through_all_declarations(farm, registry):
    """The levels of all candidates that are ever evaluated add up to alpha at most."""
    weak, bad, good = farm.bundle("weak", confuse=(0, 1)), farm.bundle("bad", confuse=(1, 2)), farm.bundle("good")
    registry.propose(weak, evidence(0.965), RULES)
    farm.declare(registry, bad, farm.bundle("other"))
    assert registry.state().position(version(bad)) == 1
    checks = farm.declare(registry, good, manifest=farm.later).checks
    assert registry.state().position(version(good)) == 3
    with pytest.raises(Refused, match="not declared"):
        registry.state().position(version(bad))
    rows = [r for r in review.read(farm.later) if r["partition"] == "test" and r["label"] == "healthy"]
    assert checks[0]["lower"] == round(review.lower_share(SHOWN, SHOWN, len(rows), 0.05 / 6), 4)


# Releases ---------------------------------------------------------------------------------------


def test_a_better_model_is_released_for_the_field_and_the_service_applies_its_threshold(farm, tmp_path):
    """Nothing is replaced here: the registry also times the complete service in a process of its own."""
    registry = registry_of(farm, tmp_path)
    weak, good = farm.bundle("weak", confuse=(0, 1)), farm.bundle("good")
    assert registry.propose(weak, evidence(0.965), RULES).release
    assert registry.pointer.read_text() == f"MODEL={version(weak)}\nSCOPE=laboratory\n"
    farm.declare(registry, good)
    decision = registry.propose(good, evidence(0.985), RULES, farm.field.photographs)
    assert decision.failed == [] and len(decision.checks) == 12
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
    farm.declare(registry, good)
    decision = registry.propose(
        good, evidence(0.5), RULES, farm.field.photographs
    )  # the stored laboratory evidence counts
    assert decision.release and len(decision.checks) == 7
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
    farm.declare(registry, bad, good)
    assert not registry.propose(
        bad, evidence(0.9), RULES, farm.field.photographs
    ).release  # fails in the laboratory already, so nothing is measured in the field
    decision = registry.propose(bad, evidence(0.985), THIRD, farm.field.photographs)
    assert {"external accuracy: higher", "selective risk: at most 10%"} <= set(decision.failed)
    first, second = registry.events()[-2:]
    assert first["scope"] == "field" and "external" not in first
    assert (second["action"], second["scope"], second["external"]["proposal"]) == ("reject", "field", 1)
    assert registry.state().served == version(good)
    assert registry.propose(good, evidence(0.965), RULES, farm.field.photographs).release
    assert registry.events()[-1]["external"]["proposal"] == 2  # the second candidate needs more evidence


# Ways round -------------------------------------------------------------------------------------


def test_photographs_that_are_missing_or_exchanged_stop_the_release(farm, registry, tmp_path):
    good = farm.bundle("good")
    registry.propose(good, evidence(0.965), RULES)
    farm.declare(registry, good)
    before = registry.history.read_bytes()
    copies = tmp_path / "copies"
    shutil.copytree(farm.field.photographs, copies)
    first, second = (copies / f"{row['sha256']}.jpg" for row in review.read(farm.field.manifest)[:2])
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
    farm.declare(registry, good)
    registry.propose(good, None, RULES, farm.field.photographs)
    assert service(registry).threshold > 0
    with pytest.raises(BundleError, match="has not released"):
        Predictor(other, 1, "field", registry.clearance)  # the record of another model
    event = json.loads(registry.clearance.read_text())
    for change in (
        {"external": event["external"] | {"threshold": 0.01}},
        {"external": {k: v for k, v in event["external"].items() if k != "review"}},
        {"failed": ["coverage"]},
        {"bundle": "0"},
    ):
        record = tmp_path / "edited.json"
        record.write_text(json.dumps(event | change))
        with pytest.raises(BundleError, match="has not released|No release"):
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
    lab = registry.events()[-1]
    farm.declare(registry, bad, good)
    plan, kept = registry.events()[-1], registry.history.read_text()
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
    terms = {"manifest": manifest, "review": plan["review"], "compared_with": None}
    invented = {"evidence": "0" * 64, "threshold": 0.5, "proposal": 2, **terms}
    refused(claim | {"external": invented}, "cannot be read")

    # the evidence of a model that failed, and the one of another model that passed
    registry.propose(bad, evidence(0.985), RULES, farm.field.photographs)
    failed = registry.events()[-1]["external"]
    registry.history.write_text(kept)
    registry.mark(registry.chain())
    assert failed["threshold"] is None
    target = registry.bundle(version(bad))
    shutil.copytree(bad, target)
    stolen = claim | {"model": version(bad), "bundle": checksum(target / "bundle.json")}
    refused(stolen | {"external": failed}, "does not support")
    refused(stolen | {"external": failed | {"threshold": 0.5}}, "does not support")
    good_evidence = measure.measure(good, farm.field)
    good_evidence.save(registry.folder / "evidence")
    other = {"evidence": good_evidence.identity, "threshold": 0.5, **terms}
    with_other = other | {"compared_with": failed["compared_with"], "proposal": 1}
    refused(stolen | {"external": with_other}, "belongs to another model")
    # right model, but not the threshold of its evidence
    refused(claim | {"external": other | {"proposal": 2}}, "does not support")


def test_a_release_without_its_comparison_or_with_a_wrong_count_is_refused(farm, registry):
    """A better model replaces a weak one. The record may not hide the comparison or the number of attempts."""
    weak, bad, good = farm.bundle("weak", confuse=(0, 1)), farm.bundle("bad", confuse=(1, 2)), farm.bundle("good")
    registry.propose(weak, evidence(0.965), RULES)
    farm.declare(registry, bad, good)
    registry.propose(bad, evidence(0.985), RULES, farm.field.photographs)
    kept = registry.history.read_text()
    assert registry.propose(good, evidence(0.985), THIRD, farm.field.photographs).release
    event = {k: v for k, v in registry.events()[-1].items() if k not in ("before", "sum", "time")}
    assert event["external"]["proposal"] == 2
    good_alone = event["external"]["compared_with"]
    for change, reason in (
        ({"compared_with": None}, "without the comparison"),
        ({"proposal": 1}, "another place than its declaration"),
        ({"manifest": "0" * 64}, "other terms than declared"),
        ({"review": "0" * 64}, "other terms than declared"),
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
    with pytest.raises(Refused, match="other terms than declared"):
        registry.state()
    assert External.load(registry.folder / "evidence", good_alone).model == version(weak)


def test_limits_that_become_stricter_end_a_release_for_the_field(farm, registry, tmp_path):
    good = farm.bundle("good")
    registry.propose(good, evidence(0.965), RULES)
    farm.declare(registry, good)
    registry.propose(good, None, RULES, farm.field.photographs)
    settings = yaml.safe_load(farm.field.params.read_text())
    limits = settings["promotion"]
    for change, accepted in (
        ({"risk": 0.2, "coverage": 0.4}, True),
        ({"risk": 0.05}, False),
        ({"coverage": 0.9}, False),
    ):
        registry.limits = tmp_path / "params.yaml"
        registry.limits.write_text(yaml.safe_dump(settings | {"promotion": limits | change}))
        if accepted:
            registry.point()
        else:
            with pytest.raises(Refused, match="easier limits than today"):
                registry.point()
    assert registry.rollback("stricter limits") == version(good) and registry.state().scope == "laboratory"


def test_evidence_and_manifest_cannot_be_changed_after_the_release(farm, registry):
    good = farm.bundle("good")
    registry.propose(good, evidence(0.965), RULES)
    farm.declare(registry, good)
    registry.propose(good, None, RULES, farm.field.photographs)
    event, folder = registry.events()[-1], registry.folder / "evidence"
    record = event["external"]
    for name in (f"{record['evidence']}.npz", f"{record['manifest']}.csv", f"{record['review']}.json"):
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
    defaults = (tmp_path / "registry", tmp_path / ".env", MANIFEST, (farm.later,), farm.field.params)
    defaults += (farm.folder / "approvers", None)
    monkeypatch.setattr(release.Registry.__init__, "__defaults__", defaults)
    monkeypatch.setattr(measure, "service_cost", lambda *_: COST)
    evidence(0.965).save(tmp_path / "e.npz")
    good = farm.bundle("good")
    propose = ["propose", "--bundle", str(good), "--evidence", str(tmp_path / "e.npz")]
    me = ["--approver", farm.signer[0], "--key", str(farm.signer[1])]
    field = [*propose, *me, "--scope", "field", "--photographs"]
    assert main(propose) == 0
    assert main([*field, str(farm.field.photographs)]) == 2
    assert "was not declared" in capsys.readouterr().out
    assert main(["sample", "--manifest", str(farm.field.manifest)]) == 2
    assert "needs the signature" in capsys.readouterr().out
    assert main(["sample", *me, "--manifest", str(farm.later)]) == 2
    assert "180 photographs of the test partition were examined" in capsys.readouterr().out
    assert main(["sample", *me, "--manifest", str(farm.field.manifest)]) == 0
    seed = capsys.readouterr().out.split()[-1]
    answers = reviewed(farm.field.manifest, tmp_path / "r.json", seed)
    declare = ["declare", *me, "--manifest", str(farm.field.manifest), "--review", str(answers), "--bundle", str(good)]
    assert main(declare) == 0
    assert "declared" in capsys.readouterr().out
    assert main([*field, str(tmp_path)]) == 2
    assert main([*field, str(Path(farm.field.photographs))]) == 0
    assert "scope field" in capsys.readouterr().out
    assert main(["status"]) == 0
    assert capsys.readouterr().out.strip().startswith("20") and main(["rollback", *me, "--reason", "x"]) == 0


def test_the_bundles_of_the_study_answer_as_the_study(farm, tmp_path, monkeypatch):
    """The step `deployment` on the small farm: three bundles, their evidence, and the external criteria."""
    results = tmp_path / "results"
    (results / "parts").mkdir(parents=True)
    rows = {r["sha256"]: r for r in review.read(farm.field.manifest)}
    names = sorted(rows)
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
        "BUNDLE": tmp_path / "served",
        "Field": lambda: farm.field,
    }.items():
        monkeypatch.setattr(deployment, name, value)
    monkeypatch.setattr(measure, "service_cost", lambda *_: COST)
    served = deployment.bundle(BASELINE, tmp_path / "served")
    deployment.main()

    found = json.loads((results / "deployment.json").read_text())
    assert found["served model"]["model"] == served["version"] and found["served model"]["failed"] == []
    for entry in found["bundles"].values():
        assert entry["against the study"]["other_class"] == 0
        assert entry["against the study"]["largest_difference"] < 1e-4
        External.load(results / "evidence", entry["evidence"])
    monkeypatch.setattr(summarise, "MEASURED", results)
    monkeypatch.setattr(summarise, "TARGETS", farm.field.manifest)
    stored, unknown = SimpleNamespace(targets=table), np.full(len(table), 0.001)
    again = summarise.promotion(farm.field.rules, stored, {"mobilenet": {"field/target": unknown}}, cells)
    assert again["alone"]["baseline"]["checks"] == found["served model"]["checks"]
    rejected = again["field reference"]["baseline"]
    assert not rejected["promoted"] and rejected["threshold"] is None, "a test that accepts nothing leaves no answers"
    assert not again["promoted"] and "external accuracy: higher" in {c["check"] for c in again["checks"]}


def test_constant_features_do_not_change_a_widened_classifier():
    rng = np.random.default_rng(0)
    x, varies = rng.normal(size=(20, 5)), np.array([True, False, True, True, False])
    model = Linear(rng.normal(size=3), np.ones(3), rng.normal(size=(3, 3)), np.zeros(3))
    wide = deployment.widened(model, varies)
    np.testing.assert_allclose(wide.probabilities(x), model.probabilities(x[:, varies]))
