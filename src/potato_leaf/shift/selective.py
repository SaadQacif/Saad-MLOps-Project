"""Classification with abstention: confidence scores, the risk-coverage trade-off, and a threshold with a guarantee.

A selective classifier answers when its score reaches a threshold. Its risk is the error rate among the answers, and
its coverage is the share of photographs that it answers. Neither number means anything without the other.
"""

from dataclasses import dataclass

import numpy as np


def confidence(probabilities):
    """Scores computed from the class probabilities. A higher score means a more confident answer."""
    p = np.asarray(probabilities, dtype=np.float64)
    ordered = np.sort(p, axis=1)
    entropy = -(p * np.log(np.maximum(p, 1e-300))).sum(axis=1)
    return {"maximum": ordered[:, -1], "margin": ordered[:, -1] - ordered[:, -2], "entropy": -entropy}


@dataclass(frozen=True)
class Distances:
    """Scores computed from the distance to the training features, which do not depend on the classifier."""

    unit: np.ndarray
    means: np.ndarray
    precision: np.ndarray
    neighbours: int

    @classmethod
    def fit(cls, x, labels, neighbours=5):
        from .align import covariance, power

        x = np.asarray(x, dtype=np.float64)
        classes = np.unique(labels)
        means = np.stack([x[labels == c].mean(axis=0) for c in classes])
        within = x - means[np.searchsorted(classes, labels)]
        precision = power(covariance(within)[1], -0.5)
        return cls(x / np.linalg.norm(x, axis=1, keepdims=True), means, precision, neighbours)

    def scores(self, x):
        """`neighbours` is the mean cosine similarity to the nearest rows, `mahalanobis` follows Lee et al. (2018)."""
        x = np.asarray(x, dtype=np.float64)
        similarity = x / np.linalg.norm(x, axis=1, keepdims=True) @ self.unit.T
        nearest = np.partition(similarity, -self.neighbours, axis=1)[:, -self.neighbours :].mean(axis=1)
        gaps = (x[:, None] - self.means) @ self.precision
        return {"neighbours": nearest, "mahalanobis": -(gaps**2).sum(axis=2).min(axis=1)}


def risk_coverage(correct, score):
    """Coverage and selective risk at every threshold, from the most confident answer to all answers.

    Tied scores cannot be separated by a threshold, so they enter together.
    """
    correct, score = np.asarray(correct, dtype=bool), np.asarray(score, dtype=np.float64)
    order = np.argsort(-score, kind="stable")
    answered = np.arange(1, len(score) + 1)
    errors = np.cumsum(~correct[order])
    last = np.append(np.diff(score[order]) != 0, True)
    return answered[last] / len(score), errors[last] / answered[last]


def area_under_risk(correct, score):
    """Area under the risk-coverage curve, and its excess over the best order of the same answers.

    The curve is a step function. Each photograph contributes the risk at the coverage where it is first answered.
    """
    coverage, risk = risk_coverage(correct, score)
    widths = np.diff(np.append(0.0, coverage))
    area = float((widths * risk).sum())
    n, right = len(correct), int(np.sum(correct))
    best = float(np.maximum(np.arange(1, n + 1) - right, 0) @ (1 / np.arange(1, n + 1)) / n)
    return area, area - best


def coverage_at_risk(correct, score, risk):
    """The largest coverage at which the observed selective risk is at most `risk`. It is an optimistic estimate."""
    coverage, observed = risk_coverage(correct, score)
    allowed = coverage[observed <= risk]
    return float(allowed.max()) if len(allowed) else 0.0


def certified_threshold(correct, score, groups, grid, risk, alpha, seed=0):
    """The lowest threshold of `grid` whose selective risk is shown to be below `risk`, or None.

    One random photograph represents each group. Among the ones that are answered at a threshold, the number of errors
    is binomial, so an exact test applies. The thresholds are tested from the strictest to the loosest, and the first
    failure ends the search. This keeps the probability that the returned threshold violates the limit at or below
    `alpha`, if the groups are independent draws from the population that is served.
    """
    from scipy.stats import binom

    correct, score = np.asarray(correct, dtype=bool), np.asarray(score, dtype=np.float64)
    mixed = np.random.default_rng(seed).permutation(len(score))
    drawn = mixed[np.unique(np.asarray(groups)[mixed], return_index=True)[1]]
    found = None
    for threshold in sorted(set(grid), reverse=True):
        answered = drawn[score[drawn] >= threshold]
        if not len(answered) or binom.cdf(np.sum(~correct[answered]), len(answered), risk) > alpha:
            break
        found = float(threshold)
    return found
