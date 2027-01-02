"""The review of the published labels by independent experts, which a release for the field requires.

`labels.py` prepares the photographs and the forms. `labels approve` writes the review, a file with every single answer
of every expert and the name of the person who is responsible for it. The registry keeps this file and computes the
agreement from the answers, so no summary has to be believed. docs/research/labels.md describes the procedure, and
Section 10 of docs/research/theory.md proves the certificate.
"""

import csv
import hashlib
import json
from datetime import date

import numpy as np

from .. import CLASSES
from ..predict import checksum
from ..release import Refused

ANSWERS = (*CLASSES, "other", "cannot tell")


def place(seed, name):
    """The position of a photograph in an order that depends on the seed. Without the seed nobody can foresee it."""
    return hashlib.sha256(f"{seed} {name}".encode()).hexdigest()


def domains(rows):
    """The rows of every class in every collection. The labels of each of these sets have to be confirmed alone."""
    found = {}
    for row in rows:
        found.setdefault((row.get("collection", ""), row["label"]), []).append(row)
    return dict(sorted(found.items()))


def drawn(rows, number, seed):
    """`number` photographs of every class in every collection, or all of them if there are fewer.

    Each photograph of such a set has the same chance, whatever its group, and none is drawn twice.
    """
    chosen = [sorted(part, key=lambda r: place(seed, r["sha256"]))[:number] for part in domains(rows).values()]
    return sorted((r for part in chosen for r in part), key=lambda r: place(seed, r["sha256"]))


def lower_share(confirmed, shown, size, alpha):
    """The exact lower confidence limit for the share of `size` photographs that the experts would confirm.

    `shown` of them were drawn at random without replacement, and `confirmed` of these were confirmed. The number of
    confirmed photographs in the sample then has a hypergeometric distribution, whether or not the photographs depend
    on each other. The limit is the smallest share that does not make the observed number improbable. A probability
    that equals `alpha` up to rounding counts as above it, so the limit is the same on every processor and never too
    high.
    """
    from scipy.stats import hypergeom

    if not 0 <= confirmed <= shown <= size or not shown:
        raise ValueError("Expected 0 <= confirmed <= shown <= size and at least one photograph that was shown.")
    numbers = np.arange(confirmed, size - shown + confirmed + 1)  # what the sample leaves possible
    possible = hypergeom.sf(confirmed - 1, size, numbers, shown) > alpha * (1 - 1e-9)
    return float(numbers[possible][0] / size)


def majority(votes):
    """The answer of more than half of the experts, or None."""
    answers, counts = np.unique(votes, return_counts=True)
    return str(answers[counts.argmax()]) if 2 * counts.max() > len(votes) else None


def read(manifest):
    with open(manifest, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def check(review, manifest, rules, seed, attempt=1):
    """Decide from the single answers whether the published labels of the test partition are confirmed.

    For every class in every collection, the share of the photographs whose published label the majority confirms has
    to lie above the limit. A photograph without a majority counts as not confirmed. The photographs are the ones that
    `drawn` names with the seed of the registry, so no expert and no investigator can choose easy ones. All sets have
    to pass, so good labels of one collection cannot make up for bad ones of another. `attempt` counts the samples that
    the registry has drawn so far, and the levels of all attempts together do not exceed `alpha`.
    """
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
    test = domains(r for r in read(manifest) if r["partition"] == "test")
    for collection in {c for c, _ in test}:
        if missing := [label for label in CLASSES if (collection, label) not in test]:
            raise Refused(f"The test partition has no photograph of the class {missing[0]} {collection}".strip() + ".")
    asked = drawn([r for part in test.values() for r in part], rules["photographs"], seed)
    for name, answers in experts.items():
        if not all(answers.get(r["sha256"]) in ANSWERS for r in asked):
            raise Refused(f"The review lacks a permitted answer of {name} for a photograph that had to be shown.")
    checks, level = [], rules["alpha"] / (attempt * (attempt + 1))
    for (collection, label), shown in domains(asked).items():
        confirmed = sum(majority([a[r["sha256"]] for a in experts.values()]) == label for r in shown)
        size = len(test[collection, label])
        lower = lower_share(confirmed, len(shown), size, level)
        name = f"{label}, {collection}" if collection else label
        checks.append(
            {
                "check": f"published label confirmed, {name}: above {rules['agreement']:.0%}",
                "value": round(confirmed / len(shown), 4),
                "photographs": len(shown),
                "of": size,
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
