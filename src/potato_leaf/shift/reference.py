"""Overlap of the domains, and the novelty test with a reference from the field: ... shift.reference NETWORK.

Two questions are answered from the stored features. Can the source be weighted to resemble the target, as weighted
conformal prediction requires? And which photographs does the novelty test reject if it is fitted on the unlabelled
adaptation partition instead of PlantVillage?
"""

import json
import sys

import numpy as np

from ..classifiers import NEWTON
from ..config import load_params
from ..data import load_manifest
from ..novelty import fit_novelty
from .collect import targets
from .experiment import Data, folds, one_per_group
from .represent import HOME, machine, stored

OUTPUT = HOME / "results/reference"
PENALTIES = (1, 10, 100, 1000, 10_000)


def effective_size(log_weights):
    """Kish's effective number of observations, and the largest share of the total weight that one of them has."""
    w = np.exp(log_weights - np.max(log_weights))
    return float(w.sum() ** 2 / (w**2).sum()), float(w.max() / w.sum())


def overlap(source, target, penalties=PENALTIES, seed=0):
    """How many source photographs remain effective when they are weighted by the estimated ratio of the densities.

    A logistic regression separates independent photographs of the two domains, and its log-odds on held-out
    photographs estimate the logarithm of the ratio. The result is given for several penalties, because a ratio that
    depends on the penalty is not identified by the data.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    x, domain = np.concatenate([source, target]), np.repeat([0, 1], [len(source), len(target)])
    order, found = StratifiedKFold(5, shuffle=True, random_state=seed), {}
    for alpha in penalties:
        regression = LogisticRegression(alpha=alpha, class_weight="balanced", **NEWTON)
        odds = cross_val_predict(
            make_pipeline(StandardScaler(), regression), x, domain, cv=order, method="decision_function"
        )
        size, largest = effective_size(odds[domain == 0])
        wrong = (odds > 0) != domain
        found[str(alpha)] = {
            "source_photographs": len(source),
            "effective": size,
            "largest_share": largest,
            "errors": [float(wrong[domain == 0].mean()), float(wrong[domain == 1].mean())],
        }
    return found


def novelty_references(data, setting, seed=0):
    """p-values of the novelty test, fitted on PlantVillage as in the service and on the adaptation partition.

    Photographs of PlantVillage are judged by a test that was fitted without their leaf. The adaptation partition has
    no value under its own test.
    """
    color, rows = data.source["color"], data.rows("adaptation")
    held_out = np.empty(len(color))
    for fitted, held in folds(data):
        held_out[held] = fit_novelty(color[fitted], data.leaves[fitted], setting, seed).p_value(color[held])
    field = fit_novelty(data.target[rows], data.groups[rows], setting, seed)
    target = field.p_value(data.target)
    target[rows] = np.nan
    return {
        "plantvillage/source": held_out,
        "field/source": field.p_value(color),
        "field/target": target,
        "field/plantdoc": field.p_value(data.plantdoc),
    }


def main(network):
    with np.load(stored(network)) as arrays:
        data = Data(dict(arrays), load_manifest(), targets())
    rng = np.random.default_rng(0)
    chosen = one_per_group(data.rows("adaptation"), data.groups, rng)
    record = {"overlap": overlap(data.source["color"][data.first], data.target[chosen]), "machine": machine()}
    values = novelty_references(data, load_params()["novelty"])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUTPUT / f"{network}.npz", **{k: v.astype(np.float32) for k, v in values.items()})
    (OUTPUT / f"{network}.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(record))


if __name__ == "__main__":
    main(sys.argv[1])
