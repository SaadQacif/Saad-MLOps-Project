"""The review of the published labels by independent experts, which a release for the field requires.

`labels.py` prepares the photographs and the forms. `labels approve` writes the review, a file with every single answer
of every expert and the name of the person who is responsible for it. The registry keeps this file and computes the
agreement from the answers, so no summary has to be believed. docs/research/labels.md describes the procedure.
"""

import csv
import hashlib
import json
from datetime import date

import numpy as np

from .. import CLASSES
from ..predict import checksum
from ..release import Refused

SEED = 20270101
ANSWERS = (*CLASSES, "other", "cannot tell")


def place(*names):
    """A position in an order that follows from the content of the photographs, and that nobody can choose."""
    return hashlib.sha256(" ".join([str(SEED), *sorted(names)]).encode()).hexdigest()


def drawn(rows, groups):
    """One photograph of `groups` groups of every class in every collection, as the rows of the manifest state them."""
    members = {}
    for row in rows:
        members.setdefault((row.get("collection", ""), row["label"]), {}).setdefault(row["group"], []).append(row)
    found = []
    for classes in members.values():
        order = sorted(classes.values(), key=lambda group: place(*(r["sha256"] for r in group)))
        found += [min(group, key=lambda r: place(r["sha256"])) for group in order[:groups]]
    return sorted(found, key=lambda r: place(r["sha256"]))


def majority(votes):
    """The answer of more than half of the experts, or None."""
    answers, counts = np.unique(votes, return_counts=True)
    return str(answers[counts.argmax()]) if 2 * counts.max() > len(votes) else None


def read(manifest):
    with open(manifest, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def check(review, manifest, rules):
    """Decide from the single answers whether the published labels of the test partition are confirmed.

    For every class, the share of the groups whose published label the majority confirms has to lie above the limit,
    by the exact lower confidence limit of a binomial share. A photograph without a majority counts as not confirmed.
    The photographs are the ones that `drawn` names, so no expert and no investigator can choose easy ones.
    """
    from scipy.stats import beta

    try:
        experts, approved = review["experts"], review["approved_by"].strip()
        date.fromisoformat(review["date"])
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise Refused(f"The review of the labels is not complete: {error!r}") from error
    if not approved:
        raise Refused("The review of the labels names nobody who is responsible for it.")
    if review.get("manifest") != checksum(manifest):
        raise Refused("The review of the labels belongs to another manifest.")
    if len({name.strip().lower() for name in experts}) < rules["experts"]:
        raise Refused(f"The review of the labels needs the answers of at least {rules['experts']} experts.")
    asked, checks = drawn([r for r in read(manifest) if r["partition"] == "test"], rules["groups"]), []
    for name, answers in experts.items():
        if not all(answers.get(r["sha256"]) in ANSWERS for r in asked):
            raise Refused(f"The review lacks a permitted answer of {name} for a photograph that had to be shown.")
    for label in CLASSES:
        rows = [r for r in asked if r["label"] == label]
        if len(rows) < rules["groups"]:
            raise Refused(f"The test partition has fewer than {rules['groups']} groups of the class {label}.")
        confirmed = sum(majority([a[r["sha256"]] for a in experts.values()]) == label for r in rows)
        lower = float(beta.ppf(rules["alpha"], confirmed, len(rows) - confirmed + 1)) if confirmed else 0.0
        checks.append(
            {
                "check": f"published label confirmed, {label}: above {rules['agreement']:.0%}",
                "value": round(confirmed / len(rows), 4),
                "groups": len(rows),
                "lower": round(lower, 4),
                "passed": lower > rules["agreement"],
            }
        )
    return checks


def load(path, identity=None):
    """Read a review, and refuse it if its checksum is not `identity`."""
    try:
        if identity and checksum(path) != identity:
            raise Refused("The stored review of the labels was changed.")
        found = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise Refused(f"The review of the labels cannot be read: {error}") from error
    if not isinstance(found, dict) or not isinstance(found.get("experts"), dict):
        raise Refused("The review of the labels does not hold the answers of the experts.")
    return found
