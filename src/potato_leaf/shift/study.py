"""The confirmatory comparisons of docs/research/protocol.md and the selection of the final method."""

import numpy as np

from . import metrics
from .models import BASELINE, NETWORKS, Cell, matrix


def right(p, labels):
    return p.argmax(axis=1) == labels


def average_right(found, cells, name, labels):
    """Share of the cells that classify each photograph correctly."""
    return np.mean([right(found[c][name], labels) for c in cells], axis=0)


def difference(found, name, labels, new, old):
    """Share of the cells `new` that classify each photograph correctly, minus the one of the cells `old`."""
    return average_right(found, new, name, labels) - average_right(found, old, name, labels)


def comparisons():
    """The cells on both sides of each confirmatory comparison."""
    return {
        "H1 representation": ([Cell("dinov2")], [BASELINE]),
        "H2 background randomization": (
            [Cell(n, "background") for n in NETWORKS],
            [Cell(n, "original") for n in NETWORKS],
        ),
        "H3 covariance alignment": ([Cell(n, "all", "coral") for n in NETWORKS], [Cell(n) for n in NETWORKS]),
    }


def hypotheses(found, name, labels, groups, seed=0):
    """The three confirmatory comparisons on one target set. `p` is adjusted by Holm's method."""
    tested = {
        title: metrics.compare(
            average_right(found, new, name, labels), average_right(found, old, name, labels), labels, groups, seed=seed
        )
        for title, (new, old) in comparisons().items()
    }
    for title, value in metrics.holm({t: v["p"] for t, v in tested.items()}).items():
        tested[title]["p_holm"] = value
    return tested


def table(found, sets):
    """All measures of every cell on every target set, with an interval for the balanced accuracy."""
    return {
        cell.name: {
            name: metrics.report(p, sets[name]["labels"])
            | {"interval": metrics.interval(right(p, sets[name]["labels"]), sets[name]["labels"], sets[name]["groups"])}
            for name, p in by_set.items()
        }
        for cell, by_set in found.items()
    }


def choose(found, labels):
    """The cell with the highest balanced accuracy on the selection partition. Ties go to the first in the matrix."""
    order = matrix()
    return max(found, key=lambda c: (metrics.balanced_accuracy(found[c]["selection"], labels), -order.index(c)))
