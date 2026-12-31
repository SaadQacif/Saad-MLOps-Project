"""Train and evaluate all cells of one network on stored features: python -m potato_leaf.shift.experiment NAME.

The output holds the probabilities of every cell for every photograph, so all statistics of the report can be
recomputed from it without the photographs and without the features.
"""

import json
import sys
import time

import numpy as np

from .. import CLASSES
from ..config import load_params
from ..data import load_manifest
from ..novelty import fit_novelty
from .align import align, mmd_test, proxy_distance
from .collect import targets
from .metrics import balanced_accuracy
from .models import ALIGNMENTS, AUGMENTATIONS, Cell, fitted, matrix, stack, train
from .represent import HOME, first_photographs, stored
from .selective import Distances

PARTS = HOME / "results/parts"
FOLDS = 5


class Data:
    """Features of one network with the classes, groups and partitions of the photographs."""

    def __init__(self, arrays, manifest, table):
        self.source = {k.removeprefix("source/"): v for k, v in arrays.items() if k.startswith("source/")}
        self.changed = {k.removeprefix("changed/"): v for k, v in arrays.items() if k.startswith("changed/")}
        self.target, self.plantdoc = arrays["target"], arrays["plantdoc"]
        self.labels = np.array([CLASSES.index(c) for c in manifest.label])
        self.leaves = manifest.leaf_id.to_numpy()
        self.first = np.flatnonzero(manifest.index.isin(first_photographs(manifest).index))
        self.classes = np.array([CLASSES.index(c) for c in table.label])
        self.groups, self.partition = table.group.to_numpy(), table.partition.to_numpy()

    def rows(self, partition):
        return np.flatnonzero(self.partition == partition)

    def __getitem__(self, partition):
        return self.target[self.rows(partition)]


def folds(data, seed=0):
    from sklearn.model_selection import StratifiedGroupKFold

    return StratifiedGroupKFold(FOLDS, shuffle=True, random_state=seed).split(data.labels, data.labels, data.leaves)


def evaluate(cell, data, settings):
    """Probabilities on the target from all source photographs, and on held-out source leaves by cross-validation."""
    everything, adaptation = np.arange(len(data.labels)), data["adaptation"]
    common = (data.source, data.labels, data.leaves)
    predict = train(cell, *common, everything, adaptation, settings)
    found = {"target": predict(data.target), "plantdoc": predict(data.plantdoc)}
    found["target"][data.rows("adaptation")] = np.nan  # the alignment has seen these photographs
    held_out = {v: np.empty((len(everything), len(CLASSES))) for v in ("color", "swapped_test")}
    simple = cell.alignment == "none" and cell.classifier == "linear"
    changes = {k: np.empty((len(data.first), len(CLASSES))) for k in data.changed if simple}
    for rows, held in folds(data):
        predict = train(cell, *common, rows, adaptation, settings)
        for version, values in held_out.items():
            values[held] = predict(data.source[version][held])
        inside = np.isin(data.first, held)
        for name, values in changes.items():
            values[inside] = predict(data.changed[name][inside])
    return found | {f"source/{k}": v for k, v in held_out.items()} | {f"changed/{k}": v for k, v in changes.items()}


def distance_scores(data, novelty, versions=AUGMENTATIONS["all"]):
    """Scores of familiarity that do not depend on the classifier, for the target and for held-out source leaves."""
    everything = np.arange(len(data.labels))

    def fit(rows):
        return Distances.fit(stack(data.source, versions, rows), np.tile(data.labels[rows], len(versions)))

    model = fit(everything)
    found = {f"target/{k}": v for k, v in model.scores(data.target).items()}
    found |= {f"plantdoc/{k}": v for k, v in model.scores(data.plantdoc).items()}
    held_out = {k: np.empty(len(everything)) for k in ("neighbours", "mahalanobis")}
    for rows, held in folds(data):
        for name, values in fit(rows).scores(data.source["color"][held]).items():
            held_out[name][held] = values
    found |= {f"source/{k}": v for k, v in held_out.items()}
    test = fit_novelty(data.source["color"], data.leaves, novelty, 0)  # original photographs only, as in the service
    return found | {"target/novelty_p": test.p_value(data.target), "plantdoc/novelty_p": test.p_value(data.plantdoc)}


def one_per_group(rows, groups, rng):
    """One random photograph of every group, so that the chosen ones do not depend on each other through a group."""
    mixed = rng.permutation(rows)
    return np.sort(mixed[np.unique(groups[mixed], return_index=True)[1]])


def distances(data, cell_versions=AUGMENTATIONS["all"], seed=0):
    """Distance between the source and photographs of the target that did not take part in the alignment."""
    rng = np.random.default_rng(seed)
    chosen = one_per_group(data.rows("selection"), data.groups, rng)
    adaptation = one_per_group(data.rows("adaptation"), data.groups, rng)
    stacked, first = stack(data.source, cell_versions, np.arange(len(data.labels))), data.source["color"][data.first]
    found = {}
    for method in ALIGNMENTS:
        moved = first if method == "none" else align(stacked, data["adaptation"], method)(first)
        value, p = mmd_test(moved, data.target[chosen], seed=seed)
        groups = data.leaves[data.first], data.groups[chosen]
        found[method] = {"mmd2": value, "p": p, "proxy": proxy_distance(moved, data.target[chosen], *groups)}
    value, p = mmd_test(data.target[adaptation], data.target[chosen], seed=seed)
    proxy = proxy_distance(data.target[adaptation], data.target[chosen], data.groups[adaptation], data.groups[chosen])
    return found | {"adaptation days against evaluation days": {"mmd2": value, "p": p, "proxy": proxy}}


def drawn(rows, classes, counts, rng):
    """A random part of `rows` with the given number of photographs of each class."""
    parts = [rng.choice(rows[classes[rows] == c], n, replace=False) for c, n in enumerate(counts)]
    return np.sort(np.concatenate(parts))


def measured(p, data, partition):
    labels = data.classes[data.rows(partition)]
    recall = [float(np.mean(p[labels == c].argmax(axis=1) == c)) for c in range(len(CLASSES))]
    return {"balanced_accuracy": balanced_accuracy(p, labels), "recall": recall}


def equal_shares(data):
    """Source photographs with the same number of every class, from which the source moments can be estimated."""
    everything, fewest = np.arange(len(data.labels)), np.bincount(data.labels).min()
    return drawn(everything, data.labels, [fewest] * len(CLASSES), np.random.default_rng(0))


def within(data, partition, settings):
    """Probabilities for one collection from classifiers trained with labels on its other groups, in five folds.

    Class and acquisition are confounded in the collection, so the accuracy is an upper bound.
    """
    from sklearn.model_selection import StratifiedGroupKFold

    x, y, groups = data[partition], data.classes[data.rows(partition)], data.groups[data.rows(partition)]
    p = np.empty((len(y), len(CLASSES)))
    for rows, held in StratifiedGroupKFold(FOLDS, shuffle=True, random_state=0).split(x, y, groups):
        p[held] = fitted("linear", x[rows], y[rows], None, settings)(x[held])
    return p


def sensitivity(data, network, settings, design, note=print):
    """Accuracy on the field collections when one choice of the protocol is changed at a time."""
    everything, adaptation = np.arange(len(data.labels)), data.rows("adaptation")
    common, found = (data.source, data.labels, data.leaves), []

    def add(study, value, predict, draw=0, **more):
        entry = {"study": study, "value": value, "draw": draw} | measured(predict(data["test"]), data, "test")
        entry["replication"] = measured(predict(data["replication"]), data, "replication")
        found.append(entry | more)
        note(study, value, draw, flush=True)

    for alpha in design["alpha"]:
        changed = settings | {"linear": {"alpha": alpha}}
        for method in ("none", "coral"):
            predict = train(Cell(network, "all", method), *common, everything, data.target[adaptation], changed)
            add("penalty", alpha, predict, alignment=method)
    for value in design["shrinkage"]:
        cell = Cell(network, "all", "coral")
        add("shrinkage", value, train(cell, *common, everything, data.target[adaptation], settings, value))
    balanced = equal_shares(data)
    for method in ALIGNMENTS[1:]:
        cell = Cell(network, "all", method)
        predict = train(cell, *common, everything, data.target[adaptation], settings, moments=balanced)
        add("source moments with equal class shares", method, predict)
    for draw in range(design["draws"]):
        rng = np.random.default_rng([1, draw])
        for size in design["sizes"]:
            rows = drawn(adaptation, data.classes, [size // 3] * 3, rng)
            predict = train(Cell(network, "all", "coral"), *common, everything, data.target[rows], settings)
            add("adaptation photographs", size, predict, draw)
        for main in range(len(CLASSES)):
            counts = [design["skewed"] // 10] * 3
            counts[main] *= 8
            rows = drawn(adaptation, data.classes, counts, rng)
            for method in ("mean", "coral"):
                predict = train(Cell(network, "all", method), *common, everything, data.target[rows], settings)
                add("one class has 80% of the adaptation set", CLASSES[main], predict, draw, alignment=method)
        for size in design["labelled"]:
            rows = drawn(adaptation, data.classes, [size // 3] * 3, rng)
            x, y = data.target[rows], data.classes[rows]
            add("target labels", size, fitted("linear", x, y, None, settings), draw, training="target")
            versions = AUGMENTATIONS["all"]
            x = np.concatenate([stack(data.source, versions, everything), *[x] * len(versions)])
            y = np.concatenate([np.tile(data.labels, len(versions)), np.tile(y, len(versions))])
            add("target labels", size, fitted("linear", x, y, None, settings), draw, training="source and target")
    return found


def exploratory(data, network, settings):
    """Analyses that were added after the first results: alignment with equal class shares, and labels of the target."""
    everything, adaptation, balanced = np.arange(len(data.labels)), data.rows("adaptation"), equal_shares(data)
    common, found = (data.source, data.labels, data.leaves), {}
    for method in ALIGNMENTS[1:]:
        cell = Cell(network, "all", method)
        predict = train(cell, *common, everything, data.target[adaptation], settings, moments=balanced)
        found[f"equal shares, {method}"] = predict(data.target)
    predict = fitted("linear", data.target[adaptation], data.classes[adaptation], None, settings)
    found["labels of the first collection"] = predict(data.target)
    for values in found.values():
        values[adaptation] = np.nan
    return found | {"labels of the second collection": within(data, "replication", settings)}


def main(network):
    params, settings = load_params(HOME / "params.yaml"), load_params()
    path = stored(network)
    with np.load(path) as arrays:
        arrays = dict(arrays)
    data = Data(arrays, load_manifest(), targets())
    PARTS.mkdir(parents=True, exist_ok=True)
    arrays, seconds = {k: arrays[k] for k in ("properties", "severity")}, {}
    for cell in (c for c in matrix() if c.network == network):
        started = time.time()
        arrays |= {f"{cell.name}/{k}": v for k, v in evaluate(cell, data, settings["classifiers"]).items()}
        seconds[cell.name] = round(time.time() - started, 1)
        print(cell.name, seconds[cell.name], "s", flush=True)
    arrays |= {f"scores/{k}": v for k, v in distance_scores(data, settings["novelty"]).items()}
    arrays |= {f"{network}/exploratory/{k}": v for k, v in exploratory(data, network, settings["classifiers"]).items()}
    record = {
        "features": json.loads(path.with_suffix(".json").read_text(encoding="utf-8")),
        "seconds": seconds,
        "distances": distances(data),
        "sensitivity": sensitivity(data, network, settings["classifiers"], params["sensitivity"]),
    }
    small = {k: v.astype(np.float16 if "/changed/" in k else np.float32) for k, v in arrays.items()}
    np.savez_compressed(PARTS / f"{network}.npz", **small)
    (PARTS / f"{network}.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
