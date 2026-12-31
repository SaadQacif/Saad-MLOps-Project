"""The external criteria for promotion: right decisions, and no way round them."""

import csv
from dataclasses import replace

import numpy as np
import pytest

from potato_leaf import CLASSES
from potato_leaf.predict import checksum
from potato_leaf.release import Refused
from potato_leaf.shift.gate import External, decide, evidence_id

RULES = {
    "alpha": 0.05,
    "class_loss": 0.05,
    "brier_loss": 0.02,
    "risk": 0.1,
    "coverage": 0.5,
    "latency_ms": 200,
    "memory_mb": 1000,
}
PER_GROUP, GROUPS = 3, 900


def distribution(labels, right, sure, rng):
    """Probabilities that name the true class where `right` and another one elsewhere."""
    named = np.where(right, labels, (labels + rng.integers(1, 3, len(labels))) % 3)
    p = np.full((len(labels), 3), (1 - sure)[:, None] / 2)
    p[np.arange(len(labels)), named] = sure
    return p


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(GROUPS), PER_GROUP)
    labels = groups % 3
    names = np.array([f"{k:064x}" for k in rng.permutation(len(groups))])
    path = tmp_path_factory.mktemp("manifest") / "targets.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        write = csv.writer(f)
        write.writerow(["sha256", "label", "group", "partition"])
        write.writerows(zip(names, np.array(CLASSES)[labels], groups, ["test"] * len(names), strict=True))
        write.writerow(["f" * 64, "healthy", "x", "adaptation"])

    def evidence(model, accuracy, seed):
        draw = np.random.default_rng(seed)
        sure = draw.uniform(0.4, 1, len(labels))
        right = draw.random(len(labels)) < np.clip(accuracy + (sure - 0.7), 0, 1)
        p = distribution(labels, right, sure, draw)
        return External(model, checksum(path), names, p, 0.6, 50.0, 300.0)

    return path, evidence, labels


def failed(world, new, served, **changed):
    path = world[0]
    return decide(new, served, RULES | changed, path, (new.model, served.model)).failed


def test_a_better_model_passes_and_an_equal_one_does_not(world):
    _, evidence, _ = world
    good, weak, same = evidence("new", 0.93, 1), evidence("served", 0.6, 2), evidence("same", 0.93, 3)
    assert failed(world, good, weak) == []
    assert "external accuracy: higher" in failed(world, same, good)


def test_each_criterion_can_stop_a_better_model(world):
    _, evidence, labels = world
    good, weak = evidence("new", 0.93, 1), evidence("served", 0.6, 2)
    healthy = labels == CLASSES.index("healthy")
    p = good.probabilities.copy()
    p[healthy] = np.roll(np.eye(3)[labels[healthy]], 1, axis=1)
    assert any("recall, healthy" in f for f in failed(world, replace(good, probabilities=p), weak))
    assert any("selective risk" in f for f in failed(world, replace(good, threshold=0.0), weak, risk=0.01))
    assert any("coverage" in f for f in failed(world, replace(good, threshold=0.99), weak))
    assert failed(world, replace(good, latency_ms=500.0), weak) == ["latency (ms)"]
    assert failed(world, replace(good, memory_mb=5000.0), weak) == ["memory (MB)"]


def test_a_model_that_never_answers_is_not_safe(world):
    _, evidence, _ = world
    silent = replace(evidence("new", 0.93, 1), threshold=2.0)
    stopped = failed(world, silent, evidence("served", 0.6, 2))
    assert any("selective risk" in f for f in stopped) and any("coverage" in f for f in stopped)


def test_the_order_of_the_rows_does_not_matter(world):
    path, evidence, _ = world
    good, weak = evidence("new", 0.93, 1), evidence("served", 0.6, 2)
    order = np.random.default_rng(5).permutation(len(good.photographs))
    mixed = replace(good, photographs=good.photographs[order], probabilities=good.probabilities[order])
    first = decide(good, weak, RULES, path, ("new", "served"))
    second = decide(mixed, weak, RULES, path, ("new", "served"))
    assert [c["passed"] for c in first.checks] == [c["passed"] for c in second.checks]
    np.testing.assert_allclose([c["mean"] for c in first.checks], [c["mean"] for c in second.checks])
    assert evidence_id(good) == evidence_id(mixed) != evidence_id(weak)


def test_answers_that_were_moved_to_other_photographs_lose_their_value(world):
    """Permuting the answers but not the names is the same as answering at random."""
    _, evidence, _ = world
    good = evidence("new", 0.93, 1)
    order = np.random.default_rng(6).permutation(len(good.photographs))
    moved = replace(good, probabilities=good.probabilities[order])
    assert "external accuracy: higher" in failed(world, moved, evidence("served", 0.6, 2))


def test_evidence_that_does_not_fit_is_refused(world):
    path, evidence, _ = world
    good, weak = evidence("new", 0.93, 1), evidence("served", 0.6, 2)
    twice = good.photographs.copy()
    twice[0] = twice[1]
    cases = {
        "another model": (good, ("other", "served")),
        "another manifest": (replace(good, manifest="0" * 64), ("new", "served")),
        "a photograph twice": (replace(good, photographs=twice), ("new", "served")),
        "a missing photograph": (
            replace(good, photographs=good.photographs[1:], probabilities=good.probabilities[1:]),
            ("new", "served"),
        ),
    }
    for reason, (new, models) in cases.items():
        with pytest.raises(Refused):
            decide(new, weak, RULES, path, models)
            pytest.fail(reason)


@pytest.mark.parametrize("value", [np.nan, -0.1, 0.9])
def test_rows_that_are_no_distribution_are_refused(world, value):
    good = world[1]("new", 0.93, 1)
    p = good.probabilities.copy()
    p[3] = value
    with pytest.raises(Refused):
        replace(good, probabilities=p)
    with pytest.raises(Refused):
        replace(good, latency_ms=0.0)
