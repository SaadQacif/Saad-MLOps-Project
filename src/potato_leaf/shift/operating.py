"""Behaviour of the deployed policy: weights of the photographs, policies for abstention, and stability of certificates.

A policy decides which photographs receive a diagnosis. The service combines two decisions, the novelty test and a
threshold on the maximum probability, so they are evaluated together as well as separately.
"""

import numpy as np

from .metrics import BINS, multiplicities
from .selective import (
    certificate,
    certified_by_sums,
    certified_threshold,
    evidence_of_risk,
    representatives,
    thresholds,
)

LEVEL = 0.01 - 1e-6  # of the novelty test; the stored p-values have single precision
DRAWS = 1000
SHARED = 10  # most groups of one plant that the sensitivity of a certificate considers


def weights(groups, by_group):
    """Equal weights for the photographs, or weights that give every group the same total."""
    size = np.unique(groups, return_inverse=True, return_counts=True)
    return 1 / size[2][size[1]] if by_group else np.ones(len(groups))


def measures(p, labels, groups, answered, by_group=False, count=2000, seed=0):
    """Accuracy, calibration, coverage and selective risk, weighted by photograph or by group.

    Intervals of 95% come from samples of whole groups. The risk is the ratio of two sums that vary together.
    """
    p, w = np.asarray(p, dtype=np.float64), weights(groups, by_group)
    right, stated = p.argmax(axis=1) == labels, p.max(axis=1)
    brier = ((p - np.eye(p.shape[1])[labels]) ** 2).sum(axis=1)
    bins = np.array_split(np.argsort(stated, kind="stable"), min(BINS, len(labels)))
    recall = [np.average(right[labels == c], weights=w[labels == c]) for c in np.unique(labels)]
    index = np.unique(groups, return_inverse=True)[1]
    sums = np.stack([np.bincount(index, w * x) for x in (np.ones(len(w)), answered, answered & ~right)], axis=1)
    drawn = multiplicities(index, labels, count, seed) @ sums

    def ratio(above, below):
        if not sums[:, below].sum():
            return None
        values = drawn[:, above] / np.where(drawn[:, below] > 0, drawn[:, below], np.nan)
        low, high = np.nanquantile(values, [0.025, 0.975])
        return {"value": float(sums[:, above].sum() / sums[:, below].sum()), "low": float(low), "high": float(high)}

    def risk_of(rows):
        return float(np.average(~right[rows], weights=w[rows])) if rows.any() else None

    return {
        "balanced_accuracy": float(np.mean(recall)),
        "brier": float(np.average(brier, weights=w)),
        "calibration_error": float(sum(abs(w[b] @ (stated[b] - right[b])) for b in bins) / w.sum()),
        "coverage": ratio(1, 0),
        "risk": ratio(2, 1),
        # with other proportions of the classes, the risk is another average of these values and never above the largest
        "risk_by_class": [risk_of(answered & (labels == c)) for c in range(p.shape[1])],
    }


def stability(correct, score, groups, grid, risk, alpha, largest):
    """How a certificate depends on the random draw of one photograph of each group.

    `found` is the share of the draws in which some threshold is certified. `combined` is the threshold that is
    certified by twice the mean of the p-values over all draws, which does not depend on a single draw.
    """
    strict = sorted(set(grid), reverse=True)
    p = np.empty((DRAWS, len(strict)))
    for seed in range(DRAWS):
        rows = representatives(groups, largest, seed)
        p[seed] = [certificate(correct[rows], score[rows], t, risk)[2] for t in strict]
    passed = np.logical_and.accumulate(2 * p.mean(axis=0) <= alpha)
    return {
        "found": float((p[:, 0] <= alpha).mean()),
        "combined": float(strict[passed.sum() - 1]) if passed.any() else None,
        "p of the strictest threshold": float(min(1, 2 * p[:, 0].mean())),
    }


def tolerance(known, threshold, risk, alpha, largest):
    """How many groups may show the same plant before the evidence no longer suffices, or 0 if it never does.

    The groups follow from the capture times, so nobody has verified that two of them show different plants.
    """
    enough = [evidence_of_risk(*known, threshold, risk, largest, n) >= 1 / alpha for n in range(1, SHARED + 1)]
    return SHARED if all(enough) else enough.index(False)


def certificates(correct, score, selection, groups, settings, models, largest):
    """Every certificate for one method: for groups, for photographs, over all draws, and for all claims at once.

    The ones from sums over groups use all photographs and need no draw. They hold for the fixed strata of the study.
    """
    grid, found = thresholds(selection), {}
    claims = models * len(settings["risks"])
    for risk in settings["risks"]:
        known = correct, score, groups, grid, risk
        found[str(risk)] = {
            "group": certified_threshold(*known, settings["alpha"]),
            "photograph": certified_threshold(*known, settings["alpha"], largest),
            "group, all claims together": certified_threshold(*known, settings["alpha"] / claims),
            "sums over groups": certified_by_sums(*known, settings["alpha"], largest),
            "sums over groups, all claims together": certified_by_sums(*known, settings["alpha"] / claims, largest),
            "evidence at the strictest threshold": evidence_of_risk(*known[:3], max(grid), risk, largest),
            "groups of one plant": tolerance(known[:3], max(grid), risk, settings["alpha"], largest),
            "stability, group": stability(*known, settings["alpha"], None),
            "stability, photograph": stability(*known, settings["alpha"], largest),
        }
    return found


def policies(stated, familiar, threshold):
    """Which photographs receive a diagnosis under each policy."""
    sure = stated >= (np.inf if threshold is None else threshold)
    found = {"none": np.ones(len(stated), bool), "threshold": sure}
    for reference, accepted in familiar.items():
        found |= {f"novelty, {reference}": accepted, f"novelty, {reference}, and threshold": accepted & sure}
    return found
