"""Decides whether a model satisfies the external criteria for promotion. docs/research/promotion.md states them.

The criteria add to the rules of `potato_leaf.release`, which remain in force on the source domain. A model has to
pass both. The evidence holds only the checksums of the photographs and the probabilities. Classes and groups are
looked up in the manifest of the collection, so an exchange of labels or rows inside the evidence has no effect.
"""

import csv
from dataclasses import dataclass

import numpy as np

from .. import CLASSES
from ..bets import e_value
from ..config import fingerprint
from ..predict import checksum
from ..release import Decision, Refused


@dataclass(frozen=True)
class External:
    """The answers of one model on the test partition, and what it costs to compute them."""

    model: str  # identifier of the bundle, which is a checksum of its content
    manifest: str  # checksum of the manifest whose test partition was evaluated
    photographs: np.ndarray  # SHA-256 of each photograph
    probabilities: np.ndarray
    threshold: float  # on the maximum probability, fixed before the test partition was used
    latency_ms: float
    memory_mb: float

    def __post_init__(self):
        p = self.probabilities
        if p.shape != (len(self.photographs), len(CLASSES)):
            raise Refused(f"The evidence has shape {p.shape}, expected ({len(self.photographs)}, {len(CLASSES)}).")
        if not np.isfinite(p).all() or (p < 0).any() or np.abs(p.sum(axis=1) - 1).max(initial=0) > 1e-6:
            raise Refused("The evidence holds a row that is not a probability distribution.")
        if not (np.isfinite([self.latency_ms, self.memory_mb]).all() and self.latency_ms > 0 and self.memory_mb > 0):
            raise Refused("The latency and the memory have to be measured.")


def expected(manifest, partition="test"):
    """Class and group of every photograph of the partition, in the order of the checksums."""
    with open(manifest, encoding="utf-8", newline="") as f:
        rows = sorted((r["sha256"], r["label"], r["group"]) for r in csv.DictReader(f) if r["partition"] == partition)
    if len({r[0] for r in rows}) != len(rows):
        raise Refused("The manifest lists a photograph twice.")
    names, labels, groups = (np.array(column) for column in zip(*rows, strict=True))
    return names, np.array([CLASSES.index(c) for c in labels]), np.unique(groups, return_inverse=True)[1]


def aligned(evidence, manifest, model, names):
    """The probabilities in the order of the manifest, if the evidence covers exactly its test partition."""
    if evidence.model != model:
        raise Refused(f"The evidence belongs to {evidence.model}, not to {model}.")
    if evidence.manifest != checksum(manifest):
        raise Refused("The evidence was measured on another manifest.")
    order = np.argsort(evidence.photographs)
    if not np.array_equal(evidence.photographs[order], names):
        raise Refused("The evidence does not cover every photograph of the test partition exactly once.")
    return evidence.probabilities[order]


def group_means(values, groups, chosen=None):
    """One value per group: the mean over its photographs, or over the chosen ones where a group has any."""
    chosen = np.ones(len(values), dtype=bool) if chosen is None else chosen
    count, total = np.bincount(groups, chosen), np.bincount(groups, values * chosen)
    return total[count > 0] / count[count > 0]


def quantities(p, labels, threshold, risk):
    """Per photograph: correctness, Brier score scaled to [0, 1], answered or not, and excess risk of the answers."""
    right = (p.argmax(axis=1) == labels).astype(float)
    answered = (p.max(axis=1) >= threshold).astype(float)
    brier = ((p - np.eye(p.shape[1])[labels]) ** 2).sum(axis=1) / 2
    return right, brier, answered, answered * (1 - right - risk)


def decide(new, served, rules, manifest, models, proposal=1):
    """Every criterion has to pass. `models` names the bundles that the two sets of evidence must belong to."""
    names, labels, groups = expected(manifest)
    p, q = (aligned(e, manifest, m, names) for e, m in zip((new, served), models, strict=True))
    needed, checks = proposal * (proposal + 1) / rules["alpha"], []
    right, brier, answered, excess = quantities(p, labels, new.threshold, rules["risk"])
    right_before, brier_before, *_ = quantities(q, labels, served.threshold, rules["risk"])

    def add(name, values, margin=0.0):
        value = e_value(values, margin)
        checks.append(
            {
                "check": name,
                "mean": round(float(np.mean(values)), 4),
                "groups": len(values),
                "evidence": float(f"{value:.4g}"),
                "passed": bool(value >= needed),
            }
        )

    def limit(name, value, most):
        checks.append({"check": name, "mean": round(float(value), 1), "limit": most, "passed": bool(value <= most)})

    add("external accuracy: higher", group_means(right - right_before, groups))
    for i, name in enumerate(CLASSES):
        difference = group_means(right - right_before, groups, labels == i)
        margin = rules["class_loss"]
        add(f"external recall, {name}: loses less than {100 * margin:g} points", difference, margin)
    add("external Brier score: not worse", group_means(brier_before - brier, groups), rules["brier_loss"])
    add(f"selective risk: at most {rules['risk']:.0%}", -group_means(excess, groups))
    add(f"coverage: at least {rules['coverage']:.0%}", group_means(answered, groups) - 1, 1 - rules["coverage"])
    limit("latency (ms)", new.latency_ms, rules["latency_ms"])
    limit("memory (MB)", new.memory_mb, rules["memory_mb"])
    return Decision(all(c["passed"] for c in checks), checks)


def evidence_id(evidence):
    """Checksum of the evidence, for the history of the registry."""
    rows = sorted(zip(evidence.photographs.tolist(), evidence.probabilities.round(9).tolist(), strict=True))
    return fingerprint([evidence.model, evidence.manifest, evidence.threshold, rows])
