"""Decides whether a model may be used on photographs from the field. docs/research/promotion.md states the criteria.

The criteria add to the rules of `potato_leaf.release`, which remain in force on the source domain. The registry calls
this module for every release in the scope `field`. All criteria refer to photographs. The photographs of one group
depend on each other, so each group enters the tests with the sum over its photographs, and large groups count more.
If the manifest has a column `unit`, such as one visit to one farm, the units take the place of the groups, and the
decision then refers to a population of such units. If the test partition holds several collections, every criterion
has to be satisfied on each of them.
"""

import csv
import hashlib
import json
from dataclasses import dataclass, fields
from typing import NamedTuple

import numpy as np

from .. import CLASSES
from ..bets import evidence_of_gain
from ..predict import checksum
from ..release import Decision, Refused
from .selective import certified_by_sums, thresholds

PARTITIONS = ("selection", "calibration", "test")


@dataclass(frozen=True)
class External:
    """What `measure` found for one bundle on the three partitions. It states no class, group or partition."""

    model: str  # identifier of the bundle
    bundle: str  # SHA-256 of bundle.json, which holds the SHA-256 of every file of the bundle
    manifest: str  # SHA-256 of the manifest of the photographs
    rules: dict  # the limits and the evaluation settings
    evaluator: dict  # SHA-256 of the evaluating code, and the versions of the packages that compute the numbers
    cost: dict  # measured latency and memory of the complete service, with the machine
    false_alarm: float  # level of the novelty test
    photographs: np.ndarray  # SHA-256 of each photograph
    probabilities: np.ndarray
    familiarity: np.ndarray  # p-value of the novelty test

    def __post_init__(self):
        p, n = self.probabilities, len(self.photographs)
        if p.shape != (n, len(CLASSES)) or self.familiarity.shape != (n,):
            raise Refused(f"The evidence has shapes {p.shape} and {self.familiarity.shape} for {n} photographs.")
        if not np.isfinite(p).all() or (p < 0).any() or np.abs(p.sum(axis=1) - 1).max(initial=0) > 1e-6:
            raise Refused("The evidence holds a row that is not a probability distribution.")
        if not np.all((self.familiarity > 0) & (self.familiarity <= 1)):
            raise Refused("The evidence holds a value of the novelty test that is not a p-value.")
        cost = [self.cost.get("latency_ms", np.nan), self.cost.get("memory_mb", np.nan)]
        if not (np.isfinite(cost).all() and min(cost) > 0):
            raise Refused("The latency and the memory have to be measured.")

    @property
    def settings(self):
        """Everything except the arrays."""
        names = [f.name for f in fields(self) if f.type is not np.ndarray]
        return {name: getattr(self, name) for name in names}

    @property
    def identity(self):
        """SHA-256 of the exact content. The order of the photographs does not matter, and nothing is rounded."""
        order = np.argsort(self.photographs)
        digest = hashlib.sha256(json.dumps(self.settings, sort_keys=True).encode())
        digest.update("".join(self.photographs[order].tolist()).encode())
        for values in (self.probabilities, self.familiarity):
            digest.update(values[order].astype("<f8").tobytes())
        return digest.hexdigest()

    def save(self, folder):
        """Write the evidence under its identity and return the identity."""
        arrays = {f.name: getattr(self, f.name) for f in fields(self) if f.type is np.ndarray}
        np.savez_compressed(folder / f"{self.identity}.npz", settings=json.dumps(self.settings), **arrays)
        return self.identity

    @classmethod
    def load(cls, folder, identity):
        try:
            with np.load(folder / f"{identity}.npz", allow_pickle=False) as arrays:
                values = {k: arrays[k] for k in arrays.files}
            found = cls(**json.loads(str(values.pop("settings"))), **values)
        except Refused:
            raise
        except Exception as error:
            raise Refused(f"The external evidence {identity} cannot be read: {error}") from error
        if found.identity != identity:
            raise Refused(f"The external evidence {identity} was changed.")
        return found


def easier(rules, limits):
    """The names of the limits that are easier to satisfy in `rules` than in `limits`."""
    low = ("alpha", "class_loss", "brier_loss", "risk", "class_risk", "latency_ms", "memory_mb")
    return [k for k in low if not rules.get(k, np.inf) <= limits[k]] + [
        k for k in ("coverage", "group") if not rules.get(k, -np.inf) >= limits[k]
    ]


class Expected(NamedTuple):
    """What the manifest states about every photograph of the three partitions, in the order of the checksums."""

    names: np.ndarray
    labels: np.ndarray
    groups: np.ndarray
    partitions: np.ndarray
    collections: np.ndarray
    units: np.ndarray  # the groups, unless the manifest names larger units
    wide: bool  # whether it names them


def expected(manifest):
    with open(manifest, encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["partition"] in PARTITIONS]
    wide = bool(rows) and all(r.get("unit") for r in rows)
    columns = ("sha256", "label", "group", "partition", "collection", "unit" if wide else "group")
    rows = sorted(tuple(r.get(k) or "" for k in columns) for r in rows)
    if not rows or len({r[0] for r in rows}) != len(rows):
        raise Refused("The manifest lists a photograph twice, or none.")
    names, labels, groups, partitions, collections, units = (np.array(c) for c in zip(*rows, strict=True))

    def inside(small, large):
        """Does every value of `small` occur with one value of `large` only?"""
        return len(np.unique(np.stack([small, large]), axis=1).T) == len(np.unique(small))

    if not (inside(groups, units) and inside(units, partitions) and inside(units, collections)):
        raise Refused("A group or a unit of the manifest lies in several partitions, units or collections.")
    groups, units = (np.unique(v, return_inverse=True)[1] for v in (groups, units))
    labels = np.array([CLASSES.index(c) for c in labels])
    return Expected(names, labels, groups, partitions, collections, units, wide)


class Measured:
    """The evidence of one model beside the classes, groups and partitions of the manifest."""

    def __init__(self, evidence, rules, manifest):
        names, self.labels, self.groups, self.partitions, self.collections, self.units, wide = expected(manifest)
        self.most = None if wide else rules["group"]
        if evidence.manifest != checksum(manifest):
            raise Refused("The evidence was measured on another manifest.")
        if evidence.rules != rules:
            raise Refused("The evidence was measured with other limits or settings.")
        order = np.argsort(evidence.photographs)
        if not np.array_equal(evidence.photographs[order], names):
            raise Refused("The evidence does not cover every photograph of the three partitions exactly once.")
        sizes = np.unique(np.stack([self.groups, self.labels]), axis=1, return_counts=True)[1]
        if np.bincount(self.groups).max() > rules["group"] or len(sizes) != self.groups.max() + 1:
            raise Refused(f"A group holds several classes, or more than {rules['group']} photographs.")
        self.p = evidence.probabilities[order].astype(np.float64)
        self.right = self.p.argmax(axis=1) == self.labels
        self.brier = ((self.p - np.eye(len(CLASSES))[self.labels]) ** 2).sum(axis=1) / 2  # in [0, 1]
        # The service rejects unfamiliar photographs at every threshold, so their score lies below every threshold.
        familiar = evidence.familiarity[order] >= evidence.false_alarm
        self.score = np.where(familiar, self.p.max(axis=1), -1.0)
        self.threshold = self.certify(rules)
        self.answered = self.score >= (np.inf if self.threshold is None else self.threshold)

    def certify(self, rules):
        """The threshold of the service, from the selection and calibration partitions alone."""
        chosen = self.partitions == "selection"
        accepted = self.score[chosen & (self.score >= 0)]
        if not len(accepted):
            return None
        rows = self.partitions == "calibration"
        known = self.right[rows], self.score[rows], self.units[rows]
        return certified_by_sums(*known, thresholds(accepted), rules["risk"], rules["alpha"], self.largest(rows))

    def largest(self, rows):
        """The most photographs that a unit has among these rows. The manifest fixes it before the evaluation."""
        return self.most or int(np.bincount(self.units[rows]).max(initial=1))


def decide(new, served, rules, manifest, proposal=1):
    """Every criterion has to pass. `proposal` is the place of the model among all candidates that were ever declared.

    Without `served`, only the criteria that need no comparison are applied. They are applied to every collection of
    the test partition on its own, so the results on one farm cannot make up for those on another.

    For each criterion, the gain of a photograph has a negative or zero expectation in the sum over the test partition
    if the model violates the criterion. The gains of a group are added and divided by the largest size of a group,
    which bounds them, and a betting test decides whether the sum over the groups is positive.
    """
    found = Measured(new, rules, manifest)
    before = None if served is None else Measured(served, rules, manifest)
    if served is not None and served.evaluator != new.evaluator:
        raise Refused("The two models were not measured by the same code.")
    units, needed, checks = found.units, proposal * (proposal + 1) / rules["alpha"], []

    def add(name, value, gains, loss, rows):
        sums = np.bincount(units[rows], gains[rows])[np.unique(units[rows])] / found.largest(rows)
        evidence = evidence_of_gain(sums, loss)
        checks.append(
            {
                "check": name,
                "value": None if value is None else round(float(value), 4),
                "photographs": int(rows.sum()),
                "groups": len(sums),
                "evidence": float(f"{evidence:.4g}"),
                "passed": bool(evidence >= needed),
            }
        )

    def limit(name, value, most):
        checks.append({"check": name, "value": value, "limit": most, "passed": bool(value <= most)})

    def judge(test, where):
        """All statistical criteria for one collection."""
        if before is not None:
            gain = found.right.astype(float) - before.right
            add(f"external accuracy: higher{where}", gain[test].mean(), gain, 1.0, test)
            margin = rules["class_loss"]
            for i, name in enumerate(CLASSES):
                rows = test & (found.labels == i)
                if not rows.any():
                    raise Refused(f"The test partition has no photograph of the class {name}{where}.")
                title = f"external recall, {name}: loses less than {100 * margin:g} points{where}"
                add(title, gain[rows].mean(), gain + margin, 1 - margin, rows)
            gain, margin = before.brier - found.brier, rules["brier_loss"]
            add(f"external Brier score: not worse{where}", gain[test].mean(), gain + margin, 1 - margin, test)
        answered, wrong, risk = found.answered, ~found.right, rules["risk"]
        observed = wrong[test & answered].mean() if (test & answered).any() else None
        add(f"selective risk: at most {risk:.0%}{where}", observed, answered * (risk - wrong), 1 - risk, test)
        # the share of a class in the field is unknown, and the risk can be as high as the one of the worst class
        for i, name in enumerate(CLASSES):
            rows, most = test & (found.labels == i), rules["class_risk"]
            observed = wrong[rows & answered].mean() if (rows & answered).any() else None
            title = f"selective risk, {name}: at most {most:.0%}{where}"
            add(title, observed, answered * (most - wrong), 1 - most, rows)
        least = rules["coverage"]
        add(f"coverage: at least {least:.0%}{where}", answered[test].mean(), answered - least, least, test)

    test = found.partitions == "test"
    names = np.unique(found.collections[test])
    for name in names:
        judge(test & (found.collections == name), f" ({name})" if len(names) > 1 else "")
    limit("latency (ms)", new.cost["latency_ms"], rules["latency_ms"])
    limit("memory (MB)", new.cost["memory_mb"], rules["memory_mb"])
    return Decision(all(c["passed"] for c in checks), checks), found.threshold
