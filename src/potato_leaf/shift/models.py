"""The classifiers of the study: a network, the versions of the photographs, an alignment and a linear classifier."""

from dataclasses import asdict, dataclass

import numpy as np

from ..classifiers import fit
from .align import align

NETWORKS = ("mobilenet", "resnet50", "dinov2")
AUGMENTATIONS = {
    "original": ("color",),
    "photometric": ("color", "photometric"),
    "background": ("color", "segmented", "swapped"),
    "all": ("color", "segmented", "swapped", "camera"),  # the served recipe
}
ALIGNMENTS = ("none", "mean", "diagonal", "coral", "transport")


@dataclass(frozen=True)
class Cell:
    """One combination of methods. Everything that is not named here is the same in all cells."""

    network: str
    augmentation: str = "all"
    alignment: str = "none"
    classifier: str = "linear"

    @property
    def name(self):
        return "/".join(asdict(self).values())


BASELINE = Cell("mobilenet")


def matrix():
    """The cells of the protocol: every network with each augmentation, each alignment and a second classifier."""
    cells = [Cell(n, a) for n in NETWORKS for a in AUGMENTATIONS]
    cells += [Cell(n, "all", m) for n in NETWORKS for m in ALIGNMENTS if m != "none"]
    cells += [Cell(n, "all", m, "svm") for n in NETWORKS for m in ("none", "coral")]
    return cells


def stack(source, versions, rows):
    """The chosen photographs in each version, one version after the other."""
    return np.concatenate([source[v][rows] for v in versions])


def fitted(kind, x, labels, leaves, settings):
    """Fit a classifier on the features that vary in the training set. ResNet-50 has some that are always zero there."""
    varies = np.ptp(x, axis=0) > 0
    model = fit(kind, x[:, varies], labels, leaves, settings)
    return lambda new: model.probabilities(np.asarray(new)[:, varies])


def train(cell, source, labels, leaves, rows, unlabelled, settings, shrinkage=None, moments=None):
    """Fit one cell on the source photographs `rows` and return a function from features to probabilities.

    `unlabelled` holds target features of the adaptation partition. Their labels are not an argument, so no cell can
    use them. The source features are moved to the target, and the target features are left as they are. The moments
    of the source are estimated from `moments`, a subset of `rows`, or from all of them.
    """
    versions = AUGMENTATIONS[cell.augmentation]
    x = stack(source, versions, rows)
    if cell.alignment != "none":
        measured = x if moments is None else stack(source, versions, moments)
        x = align(measured, unlabelled, cell.alignment, shrinkage)(x)
    repeated = np.tile(rows, len(versions))
    return fitted(cell.classifier, x, labels[repeated], leaves[repeated], settings)
