"""The numerical examples of docs/research/theory.md: python -m potato_leaf.shift.examples.

They are calculations and simulations of cases that the document describes. None of them uses a photograph.
"""

import json

import numpy as np
from scipy.stats import hypergeom

from ..bets import POWERS
from ..config import ROOT, load_params
from ..novelty import simultaneous_bounds
from .review import lower_share

OUTPUT = ROOT / "research/results/examples.json"
PHOTOGRAPHS = 214  # of each class in the test partition of the first collection
LEAVES = {"test": 20, "service": 269}  # calibration leaves of the simulation and of the service


def needed(size, shown, limit, alpha):
    """The fewest confirmed photographs in a sample that certify the limit, or None."""
    return next((k for k in range(shown + 1) if lower_share(k, shown, size, alpha) > limit), None)


def pooled_labels(rules, share=0.7):
    """Two collections, one without and one with wrong labels: how often are the labels accepted?

    In the first collection the experts would confirm every photograph, and in the second the given share.
    """
    shown, limit, alpha = rules["photographs"], rules["agreement"], rules["alpha"] / 2
    size, right = PHOTOGRAPHS, round(share * PHOTOGRAPHS)
    together, alone = needed(2 * size, 2 * shown, limit, alpha), needed(size, shown, limit, alpha)
    chances = hypergeom.pmf(np.arange(shown + 1), size, right, shown)
    return {
        "photographs of each collection": size,
        "share of confirmed labels in the second": share,
        "level": alpha,
        "accepted by one pooled test": float(chances[max(together - shown, 0) :].sum()),
        "accepted by separate tests": float(hypergeom.sf(alone - 1, size, right, shown)),
    }


def confirmations(rules):
    """How many of the drawn photographs have to be confirmed for the first three samples of the registry."""
    size, shown, limit, alpha = PHOTOGRAPHS, rules["photographs"], rules["agreement"], rules["alpha"]
    return {str(k): needed(size, shown, limit, alpha / (k * (k + 1))) for k in (1, 2, 3)}


def false_alarms(leaves, limit, images, runs, corrected, seed=0):
    """Share of the deployments with a false alarm, each with its own calibration leaves."""
    rng, powers = np.random.default_rng(seed), np.array(POWERS)[:, None]
    scores = rng.random((runs, leaves))
    values = np.append(simultaneous_bounds(leaves, 0.95), 1.0) if corrected else np.arange(1, leaves + 2) / (leaves + 1)
    money, found = np.ones((2, runs)), np.zeros(runs, dtype=bool)
    for _ in range(images):
        p = values[(scores >= rng.random(runs)[:, None]).sum(axis=1)]
        money = np.maximum(money, 1) * powers * p ** (powers - 1)
        found |= money.mean(axis=0) >= limit
    return float(found.mean())


def calibration():
    """A monitor that treats the p-values of a finite calibration sample as exact, and one with corrected values."""
    setting = {"leaves": LEAVES["test"], "limit": 100_000, "images": 1000, "runs": 8000}
    found = {k: false_alarms(**setting, corrected=v) for k, v in (("marginal", False), ("corrected", True))}
    return setting | {"bound": setting["images"] / setting["limit"], "deployments with a false alarm": found}


def horizon(rules):
    """Theorem 5 for the service: one release, its calibration, and the first 1,000 images without a change."""
    monitor, images, delta = load_params()["monitor"]["mean_run"], 1000, 0.05
    smallest, run, money = float(simultaneous_bounds(LEAVES["service"], 1 - delta)[0]), 0, np.zeros(len(POWERS))
    while np.exp(money).mean() < monitor:
        money, run = money + [np.log(k * smallest ** (k - 1)) for k in POWERS], run + 1
    return {
        "images": images,
        "bound after a release for the field": rules["alpha"] + images / monitor + delta,
        "bound in the laboratory": images / monitor + delta,
        "smallest p-value": smallest,
        "images with this value until an alarm": run,
    }


def main():
    rules = load_params(ROOT / "research/params.yaml")
    result = {
        "labels of two collections": pooled_labels(rules["review"]),
        "confirmations needed of 40": confirmations(rules["review"]),
        "uncertainty of the calibration": calibration(),
        "horizon": horizon(rules["promotion"]),
    }
    OUTPUT.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
