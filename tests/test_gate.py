"""The external criteria for promotion: they refer to photographs, decide correctly, and bind every input."""

import csv
import json
from dataclasses import replace

import numpy as np
import pytest

from potato_leaf import CLASSES
from potato_leaf.bets import e_value, evidence_of_gain
from potato_leaf.config import ROOT, load_params
from potato_leaf.predict import checksum
from potato_leaf.release import Refused
from potato_leaf.shift.gate import PARTITIONS, External, Measured, decide, expected
from potato_leaf.shift.manifest import PER_GROUP

RULES = {
    "alpha": 0.05,
    "class_loss": 0.05,
    "brier_loss": 0.02,
    "risk": 0.1,
    "coverage": 0.5,
    "latency_ms": 200,
    "memory_mb": 1000,
    "group": 5,
    "timed": 1,
}
COST = {"latency_ms": 50.0, "memory_mb": 300.0}


def write_manifest(path, labels, groups, partitions):
    names = np.array([f"{k:064x}" for k in range(len(labels))])
    with open(path, "w", newline="", encoding="utf-8") as f:
        write = csv.writer(f)
        write.writerow(["sha256", "label", "group", "partition"])
        write.writerows(zip(names, np.array(CLASSES)[labels], groups, partitions, strict=True))
        write.writerow(["f" * 64, "healthy", "x", "adaptation"])
    return names


def external(path, names, p, model="new", rules=RULES):
    return External(
        model=model,
        bundle="b" * 64,
        manifest=checksum(path),
        rules=rules,
        evaluator={"code": "c"},
        cost=COST,
        false_alarm=0.01,
        photographs=names,
        probabilities=p,
        familiarity=np.full(len(names), 0.5),
    )


def distribution(labels, right, sure, rng):
    """Probabilities that name the true class where `right` and another one elsewhere."""
    named = np.where(right, labels, (labels + rng.integers(1, 3, len(labels))) % 3)
    p = np.full((len(labels), 3), (1 - sure)[:, None] / 2)
    p[np.arange(len(labels)), named] = sure
    return p / p.sum(axis=1, keepdims=True)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """Groups of one to five photographs: 60 for the selection, 450 for the calibration and 900 for the test."""
    rng, counts = np.random.default_rng(0), {"selection": 60, "calibration": 450, "test": 900}
    where = np.repeat(PARTITIONS, [counts[p] for p in PARTITIONS])
    sizes = rng.integers(1, 6, len(where))
    groups = np.repeat(np.arange(len(where)), sizes)
    labels, path = groups % 3, tmp_path_factory.mktemp("manifest") / "targets.csv"
    names = write_manifest(path, labels, groups, where[groups])

    def evidence(model, accuracy, seed):
        draw = np.random.default_rng(seed)
        sure = draw.uniform(0.4, 1, len(labels))
        right = draw.random(len(labels)) < np.clip(accuracy + 0.5 * (sure - 0.7), 0, 1)
        return external(path, names, distribution(labels, right, sure, draw), model)

    return path, evidence, labels


def failed(world, new, served, **changed):
    rules = RULES | changed
    return decide(replace(new, rules=rules), served and replace(served, rules=rules), rules, world[0])[0].failed


# What is measured -------------------------------------------------------------------------------


def test_the_error_rate_of_photographs_decides_and_not_the_one_of_groups(tmp_path):
    """In the test partition, 1,000 single photographs of each class are right and 70 groups of five are wrong.

    7% of the groups are wrong but 26% of the photographs, and the criterion speaks of photographs.
    """
    sizes = np.tile(np.r_[np.ones(1000, int), np.full(70, 5)], 3)
    groups, labels = np.repeat(np.arange(len(sizes)), sizes), np.repeat(np.arange(3), 1350)
    right = np.tile(np.repeat([True, False], [1000, 350]), 3)
    means = np.bincount(groups, ~right) / sizes
    assert means.mean() < 0.07 and np.mean(~right) > 0.25
    assert e_value(RULES["risk"] - means) > 1e6  # the means of the groups would support the criterion

    path, n = tmp_path / "targets.csv", len(labels)
    everywhere = np.concatenate([groups + k * len(sizes) for k in range(3)])
    names = write_manifest(path, np.tile(labels, 3), everywhere, np.repeat(PARTITIONS, n))
    right = np.concatenate([np.ones(2 * n, bool), right])  # the other partitions give a threshold
    p = distribution(np.tile(labels, 3), right, np.full(3 * n, 0.98), np.random.default_rng(0))
    for risk in (0.1, 0.2):
        rules = RULES | {"risk": risk}
        decision, threshold = decide(external(path, names, p, rules=rules), None, rules, path)
        assert threshold is not None
        assert decision.failed == [f"selective risk: at most {risk:.0%}"]
        assert decision.checks[0]["value"] == 0.2593 and decision.checks[0]["evidence"] < 1


def test_a_model_at_the_limit_is_rarely_accepted():
    """All errors lie in the large groups, and the error rate of the photographs is exactly the limit of 20%."""
    rng, repeats, sizes = np.random.default_rng(1), 400, np.repeat([1, 5], 300)
    chance = np.where(sizes == 5, 0.2 * sizes.sum() / (5 * 300), 0.0)
    wrong = rng.random((repeats, len(sizes))) < chance  # the photographs of a group are right or wrong together
    accepted = [evidence_of_gain(sizes * (0.2 - w) / 5, 0.8) >= 20 for w in wrong]
    by_group = [evidence_of_gain(0.2 - w, 0.8) >= 20 for w in wrong]
    assert np.mean(accepted) <= 0.05 and np.mean(by_group) > 0.5


def test_the_limits_of_the_study_fit_its_manifest():
    rules = load_params(ROOT / "research/params.yaml")["promotion"]
    assert set(rules) == set(RULES) and rules["group"] == PER_GROUP
    path = ROOT / "research/data/targets.csv"
    names, labels, groups, partitions, collections = expected(path)
    assert set(collections) == {"tanzania-2023"}
    assert {p: int((partitions == p).sum()) for p in PARTITIONS} == {"selection": 219, "calibration": 390, "test": 642}
    p = distribution(labels, np.ones(len(labels), bool), np.full(len(labels), 0.9), np.random.default_rng(0))
    Measured(external(path, names, p, rules=rules), rules, path)
    assert np.bincount(groups).max() == PER_GROUP


# Decisions --------------------------------------------------------------------------------------


def test_a_better_model_passes_and_an_equal_one_does_not(world):
    _, evidence, _ = world
    good, weak, same = evidence("new", 0.97, 1), evidence("served", 0.6, 2), evidence("same", 0.97, 3)
    assert failed(world, good, weak) == []
    assert failed(world, good, None) == []
    assert "external accuracy: higher" in failed(world, same, good)


def test_each_criterion_can_stop_a_better_model(world):
    _, evidence, labels = world
    good, weak = evidence("new", 0.97, 1), evidence("served", 0.6, 2)
    healthy = labels == CLASSES.index("healthy")
    p = good.probabilities.copy()
    p[healthy] = np.roll(np.eye(3)[labels[healthy]], 1, axis=1)
    assert any("recall, healthy" in f for f in failed(world, replace(good, probabilities=p), weak))
    assert any("coverage" in f for f in failed(world, good, weak, risk=0.01))
    assert any("selective risk" in f for f in failed(world, good, weak, risk=0.01))
    assert failed(world, replace(good, cost=COST | {"latency_ms": 500.0}), weak) == ["latency (ms)"]
    assert failed(world, replace(good, cost=COST | {"memory_mb": 5000.0}), weak) == ["memory (MB)"]


def test_a_model_that_rejects_everything_is_not_safe(world):
    """The novelty test withholds every answer, as it does on most photographs from farms."""
    good = world[1]("new", 0.97, 1)
    silent = replace(good, familiarity=np.full(len(good.familiarity), 0.005))
    for served in (None, world[1]("served", 0.6, 2)):
        stopped = failed(world, silent, served)
        assert any("selective risk" in f for f in stopped) and any("coverage" in f for f in stopped)


def test_rejected_photographs_count_as_not_answered(world):
    path, evidence, labels = world
    good = evidence("new", 0.97, 1)
    strange = np.random.default_rng(4).random(len(labels)) < 0.4
    found = Measured(replace(good, familiarity=np.where(strange, 0.005, 0.5)), RULES, path)
    assert found.threshold is not None and not found.answered[strange].any()
    np.testing.assert_array_equal(found.answered[~strange], good.probabilities.max(axis=1)[~strange] >= found.threshold)


def test_the_order_of_the_rows_does_not_matter(world):
    path, evidence, _ = world
    good, weak = evidence("new", 0.97, 1), evidence("served", 0.6, 2)
    order = np.random.default_rng(5).permutation(len(good.photographs))
    arrays = ("photographs", "probabilities", "familiarity")
    mixed = replace(good, **{name: getattr(good, name)[order] for name in arrays})
    assert decide(good, weak, RULES, path) == decide(mixed, weak, RULES, path)
    assert good.identity == mixed.identity != weak.identity


def test_answers_that_were_moved_to_other_photographs_lose_their_value(world):
    """Permuting the answers but not the names is the same as answering at random."""
    good = world[1]("new", 0.97, 1)
    order = np.random.default_rng(6).permutation(len(good.photographs))
    moved = replace(good, probabilities=good.probabilities[order])
    assert "external accuracy: higher" in failed(world, moved, world[1]("served", 0.6, 2))


# Binding ----------------------------------------------------------------------------------------


def test_every_input_of_the_decision_changes_the_identity(world, tmp_path):
    good = world[1]("new", 0.97, 1)
    nudged = good.probabilities.copy()
    nudged[7] = nudged[7] + np.array([1e-12, -1e-12, 0])
    strange = good.familiarity.copy()
    strange[3] = np.nextafter(strange[3], 1)
    others = {
        "model": "other",
        "bundle": "0" * 64,
        "manifest": "0" * 64,
        "rules": RULES | {"risk": 0.2},
        "evaluator": {"code": "d"},
        "cost": COST | {"latency_ms": 50.1},
        "false_alarm": 0.02,
        "probabilities": nudged,
        "familiarity": strange,
        "photographs": np.roll(good.photographs, 1),
    }
    assert set(others) == set(External.__dataclass_fields__)
    found = {replace(good, **{name: value}).identity for name, value in others.items()}
    assert len(found | {good.identity}) == len(others) + 1


def test_stored_evidence_is_read_back_exactly_or_refused(world, tmp_path):
    good = world[1]("new", 0.97, 1)
    name = good.save(tmp_path)
    again = External.load(tmp_path, name)
    assert again.identity == name and again.settings == json.loads(json.dumps(good.settings))
    np.testing.assert_array_equal(again.probabilities, good.probabilities)
    other = world[1]("new", 0.97, 2).save(tmp_path)
    (tmp_path / f"{other}.npz").replace(tmp_path / f"{name}.npz")
    with pytest.raises(Refused, match="was changed"):
        External.load(tmp_path, name)
    (tmp_path / f"{name}.npz").write_bytes(b"not an archive")
    with pytest.raises(Refused, match="cannot be read"):
        External.load(tmp_path, name)


def test_evidence_that_does_not_fit_is_refused(world):
    path, evidence, _ = world
    good, weak = evidence("new", 0.97, 1), evidence("served", 0.6, 2)
    twice = good.photographs.copy()
    twice[0] = twice[1]
    fewer = {name: getattr(good, name)[1:] for name in ("photographs", "probabilities", "familiarity")}
    cases = {
        "another manifest": replace(good, manifest="0" * 64),
        "other limits": replace(good, rules=RULES | {"risk": 0.5}),
        "a photograph twice": replace(good, photographs=twice),
        "a missing photograph": replace(good, **fewer),
        "other code": replace(good, evaluator={"code": "d"}),
    }
    for reason, new in cases.items():
        with pytest.raises(Refused):
            decide(new, weak, RULES, path)
            pytest.fail(reason)


def test_a_manifest_that_breaks_the_design_is_refused(tmp_path):
    path, n = tmp_path / "targets.csv", 12
    labels, parts = np.zeros(n, int), np.repeat(PARTITIONS, 4)
    p = np.tile([0.8, 0.1, 0.1], (n, 1))
    for reason, chosen, groups in (
        ("several partitions", labels, np.zeros(n, int)),
        ("more than 3 photographs", labels, np.arange(n) // 4),
        ("several classes", np.arange(n) % 2, np.arange(n) // 2),
    ):
        names, rules = write_manifest(path, chosen, groups, parts), RULES | {"group": 3}
        with pytest.raises(Refused, match=reason):
            Measured(external(path, names, p, rules=rules), rules, path)


@pytest.mark.parametrize("value", [np.nan, -0.1, 0.9])
def test_rows_that_are_no_distribution_are_refused(world, value):
    good = world[1]("new", 0.97, 1)
    p = good.probabilities.copy()
    p[3] = value
    for changed in (
        {"probabilities": p},
        {"cost": {"latency_ms": 0.0, "memory_mb": 1.0}},
        {"cost": {}},
        {"familiarity": good.familiarity * 0},
    ):
        with pytest.raises(Refused):
            replace(good, **changed)
