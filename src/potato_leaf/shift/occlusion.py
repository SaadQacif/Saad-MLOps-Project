"""Occlusion analysis: which parts of a photograph the prediction depends on.

python -m potato_leaf.shift.occlusion NETWORK stores the predictions with each square of a 7 by 7 grid covered. The
summary is part of `potato_leaf.shift.summarise`.
"""

import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image

from .. import CLASSES
from ..backbone import Embedder
from ..config import load_params
from ..data import load_manifest, photo_path
from ..images import SIZE, centre, preprocess
from ..versions import versions
from . import metrics
from .experiment import folds
from .models import AUGMENTATIONS, NETWORKS, Cell, train
from .networks import export, features
from .perturb import mask
from .represent import HOME, first_photographs, stored

OUTPUT = HOME / "results/occlusion"
CELLS = 7
SIDE = SIZE // CELLS


def covered(array):
    """The network input, followed by the same input with each square of the grid set to the ImageNet mean."""
    images = np.repeat(array[None], CELLS**2 + 1, axis=0)
    for k in range(CELLS**2):
        row, column = divmod(k, CELLS)
        images[k + 1, :, row * SIDE : (row + 1) * SIDE, column * SIDE : (column + 1) * SIDE] = 0
    return images


def background(segmented):
    """Share of every square that lies outside the leaf, in the order of `covered`."""
    leaf = Image.fromarray((255 * mask(segmented)).astype(np.uint8))
    leaf = np.asarray(leaf.resize((SIZE, SIZE), Image.Resampling.BICUBIC, box=centre(*leaf.size))) > 127
    return 1 - leaf.reshape(CELLS, SIDE, CELLS, SIDE).mean(axis=(1, 3)).ravel()


def log_odds(p, labels):
    """Log-odds of the true class, whose changes do not vanish when a probability is close to one."""
    chosen = np.clip(p[np.arange(len(p)), labels], 1e-12, 1 - 1e-12)
    return np.log(chosen) - np.log1p(-chosen)


def influence(odds, outside):
    """For every photograph the share of the total change of the log-odds that squares of the background cause.

    `odds` has the uncovered photograph in its first column. The change of a square on the edge of the leaf is
    divided between the leaf and the background in proportion to their areas.
    """
    change = np.abs(odds[:, 1:] - odds[:, :1])
    return (change * outside).sum(axis=1) / change.sum(axis=1)


def source_features(name, network, manifest):
    """The features that the classifiers are trained on: from `represent` if they are stored, or computed here."""
    needed = AUGMENTATIONS["all"]
    if stored(name).exists():
        with np.load(stored(name)) as arrays:
            return {v: arrays[f"source/{v}"] for v in needed}

    def prepare(pair):
        images = versions(pair[1], pair[0])
        return {v: preprocess(images[v]) for v in needed}

    return features(network, enumerate(manifest.itertuples()), prepare)


def covered_features(network, rows):
    """Features of the covered photographs, and the share of the background in every square."""
    found, outside = [], []
    for row in rows.itertuples():
        with Image.open(photo_path(row, "color")) as color, Image.open(photo_path(row, "segmented")) as segmented:
            found.append(network(covered(preprocess(color))))
            outside.append(background(segmented))
    return np.stack(found), np.stack(outside)


def store(name, odds, outside, folder):
    folder.mkdir(parents=True, exist_ok=True)
    arrays = odds | {"outside": outside}
    np.savez_compressed(folder / f"{name}.npz", **{k: v.astype(np.float32) for k, v in arrays.items()})


def main(name):
    """Log-odds of the true class for held-out leaves, for a classifier of each set of training images."""
    path = stored(name).with_suffix(".onnx")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        export(load_params(HOME / "params.yaml")["networks"][name], path)
    network, manifest, settings = Embedder(path), load_manifest(), load_params()["classifiers"]
    data = SimpleNamespace(
        labels=np.array([CLASSES.index(c) for c in manifest.label]), leaves=manifest.leaf_id.to_numpy()
    )
    source = source_features(name, network, manifest)
    first = np.flatnonzero(manifest.index.isin(first_photographs(manifest).index))
    found, outside = covered_features(network, manifest.iloc[first])
    count, views, outputs = found.shape
    odds = {a: np.empty((count, views)) for a in AUGMENTATIONS if a != "photometric"}
    for rows, held in folds(data):
        inside = np.flatnonzero(np.isin(first, held))
        labels = np.repeat(data.labels[first[inside]], views)
        for augmentation, values in odds.items():
            predict = train(Cell(name, augmentation), source, data.labels, data.leaves, rows, None, settings)
            values[inside] = log_odds(predict(found[inside].reshape(-1, outputs)), labels).reshape(-1, views)
    store(name, odds, outside, OUTPUT)
    print(name, count, "photographs with", views - 1, "covered squares each")


def summary():
    """Mean share of the influence that falls on the background, over the classes, with intervals from leaves."""
    manifest = load_manifest()
    rows = first_photographs(manifest)
    labels, leaves = np.array([CLASSES.index(c) for c in rows.label]), rows.leaf_id.to_numpy()
    found = {}
    for name in NETWORKS:
        with np.load(OUTPUT / f"{name}.npz") as arrays:
            arrays = {k: arrays[k].astype(np.float64) for k in arrays.files}
        outside = arrays.pop("outside")
        shares = {k: influence(odds, outside) for k, odds in arrays.items()}
        found[name] = {
            "area of the background": metrics.interval(outside.mean(axis=1), labels, leaves),
            "influence of the background": {k: metrics.interval(v, labels, leaves) for k, v in shares.items()},
            "background randomization against original": metrics.compare(
                shares["background"], shares["original"], labels, leaves
            ),
        }
    return found


if __name__ == "__main__":
    main(sys.argv[1])
