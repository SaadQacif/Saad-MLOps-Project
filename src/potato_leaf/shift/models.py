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


def train(cell, source, labels, leaves, rows, unlabelled, settings, shrinkage=None):
    """Fit one cell on the source photographs `rows` and return a function from features to probabilities.

    `unlabelled` holds target features of the adaptation partition. Their labels are not an argument, so no cell can
    use them. The source features are moved to the target, and the target features are left as they are.
    """
    versions = AUGMENTATIONS[cell.augmentation]
    x = stack(source, versions, rows)
    if cell.alignment != "none":
        x = align(x, unlabelled, cell.alignment, shrinkage)(x)
    repeated = np.tile(rows, len(versions))
    model = fit(cell.classifier, x, labels[repeated], leaves[repeated], settings)
    return model.probabilities


def reference(x, labels, groups, settings):
    """A linear classifier trained with labels of the target. It bounds what the representation allows."""
    return fit("linear", x, labels, groups, settings).probabilities
