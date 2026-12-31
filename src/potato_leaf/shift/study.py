"""Run the experiments of docs/research/protocol.md on stored features and write every number that the report quotes."""

import numpy as np

from . import metrics
from .models import ALIGNMENTS, AUGMENTATIONS, BASELINE, NETWORKS, Cell, matrix, train


def right(p, labels):
    return p.argmax(axis=1) == labels


def source_scores(cell, source, labels, leaves, settings, seed=0):
    """Balanced accuracy on held-out PlantVillage leaves, on the original and on replaced backgrounds."""
    from sklearn.model_selection import StratifiedGroupKFold

    p = {v: np.empty((len(labels), 3)) for v in ("color", "swapped_test")}
    for rows, held in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(labels, labels, leaves):
        predict = train(cell, source, labels, leaves, rows, None, settings)
        for version, values in p.items():
            values[held] = predict(source[version][held])
    return {v: metrics.interval(right(q, labels), labels, leaves) for v, q in p.items()}


def predictions(cells, sources, labels, leaves, targets, settings, note=lambda _: None):
    """Probabilities of every cell on every target set, trained on all source photographs.

    `targets` maps a network to the features of the target sets. Only `adaptation` is passed to the alignment.
    """
    rows, found = np.arange(len(labels)), {}
    for cell in cells:
        features = targets[cell.network]
        predict = train(cell, sources[cell.network], labels, leaves, rows, features["adaptation"], settings)
        found[cell] = {name: predict(x) for name, x in features.items() if name != "adaptation"}
        note(cell.name)
    return found


def average_right(found, cells, name, labels):
    """Share of the cells that classify each photograph correctly."""
    return np.mean([right(found[c][name], labels) for c in cells], axis=0)


def hypotheses(found, name, labels, groups, seed=0):
    """The three confirmatory comparisons on one target set. `p` is adjusted by Holm's method."""
    comparisons = {
        "H1 representation": ([Cell("dinov2")], [BASELINE]),
        "H2 background randomization": (
            [Cell(n, "background") for n in NETWORKS],
            [Cell(n, "original") for n in NETWORKS],
        ),
        "H3 covariance alignment": ([Cell(n, "all", "coral") for n in NETWORKS], [Cell(n) for n in NETWORKS]),
    }
    tested = {
        title: metrics.compare(
            average_right(found, new, name, labels), average_right(found, old, name, labels), labels, groups, seed=seed
        )
        for title, (new, old) in comparisons.items()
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


__all__ = ["ALIGNMENTS", "AUGMENTATIONS", "choose", "hypotheses", "predictions", "source_scores", "table"]
