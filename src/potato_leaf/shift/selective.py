"""Classification with abstention: confidence scores, the risk-coverage trade-off, and a threshold with a guarantee.

A selective classifier answers when its score reaches a threshold. Its risk is the error rate among the answers, and
its coverage is the share of photographs that it answers. Neither number means anything without the other.
"""

from dataclasses import dataclass

import numpy as np

from ..bets import evidence_of_gain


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


def representatives(groups, largest=None, seed=0):
    """Row numbers of photographs that do not depend on each other through a group, in increasing order of the group.

    One photograph is drawn from every group, so each group has the same weight. If `largest` is given, a group with
    n photographs takes part with probability n / `largest`. Every photograph is then drawn with probability
    1 / `largest`, and the photographs have the same weight. No group may hold more than `largest` photographs.
    """
    rng = np.random.default_rng(seed)
    mixed = rng.permutation(len(groups))
    _, first, size = np.unique(np.asarray(groups)[mixed], return_index=True, return_counts=True)
    if largest is None:
        return mixed[first]
    if size.max() > largest:
        raise ValueError(f"A group holds {size.max()} photographs, and at most {largest} were expected.")
    return mixed[first[rng.random(len(size)) < size / largest]]


def certificate(correct, score, threshold, risk):
    """Answers, errors among them, and the exact p-value of the hypothesis that the error rate is at least `risk`."""
    from scipy.stats import binom

    answered = np.asarray(score) >= threshold
    answers, errors = int(answered.sum()), int(np.sum(~np.asarray(correct, dtype=bool)[answered]))
    return answers, errors, float(binom.cdf(errors, answers, risk)) if answers else 1.0


def certified_threshold(correct, score, groups, grid, risk, alpha, largest=None, seeds=(0,)):
    """The lowest threshold of `grid` whose selective risk is shown to be below `risk`, or None.

    Independent photographs are drawn by `representatives`. Among the ones that are answered at a threshold, the
    number of errors is binomial, so an exact test applies. The thresholds are tested from the strictest to the
    loosest, and the first failure ends the search. This keeps the probability that the returned threshold violates
    the limit at or below `alpha`, if the groups are independent draws from the population that is served. The risk
    refers to a random group, or to a random photograph if `largest` is given.

    The result depends on the draw. With several seeds, twice the mean of the p-values is used. It is again a p-value,
    whatever the dependence between the draws (Vovk and Wang, 2020).
    """
    correct, score = np.asarray(correct, dtype=bool), np.asarray(score, dtype=np.float64)
    draws = [representatives(groups, largest, seed) for seed in seeds]
    found, factor = None, 1 if len(draws) == 1 else 2
    for threshold in sorted(set(grid), reverse=True):
        p = [certificate(correct[d], score[d], threshold, risk)[2] for d in draws]
        if factor * np.mean(p) > alpha:
            break
        found = float(threshold)
    return found


def evidence_of_risk(correct, score, groups, threshold, risk, largest, shared=1):
    """Evidence that the answers of all photographs at a threshold have an error rate below `risk`.

    Every group enters with the sum over its photographs, so neither a random draw nor groups of equal size or equal
    distribution are needed. The evidence is an e-value, which reaches 1 / alpha with probability at most alpha if the
    rate of errors among the answers, expected over repeated samples of groups from the same strata, is at least
    `risk`. With `shared`, this also holds if up to so many groups show the same plant.
    """
    index = np.unique(groups, return_inverse=True)[1]
    if np.bincount(index).max() > largest:
        raise ValueError(f"A group holds more than {largest} photographs.")
    answered, wrong = np.asarray(score) >= threshold, ~np.asarray(correct, dtype=bool)
    return evidence_of_gain(np.bincount(index, answered * (risk - wrong)) / largest, 1 - risk, shared)


def certified_by_sums(correct, score, groups, grid, risk, alpha, largest):
    """Like `certified_threshold`, with the test for sums over groups, or None.

    The probability that the returned threshold has a risk of at least `risk` in repeated samples of groups from the
    same strata is at most `alpha`. The groups have to be independent.
    """
    found = None
    for threshold in sorted(set(grid), reverse=True):
        if evidence_of_risk(correct, score, groups, threshold, risk, largest) < 1 / alpha:
            break
        found = float(threshold)
    return found


# The strictest threshold keeps half of the photographs. Fewer answers would leave too few groups for a test.
SHARES = np.arange(0.05, 0.501, 0.05)


def thresholds(score):
    """The grid of thresholds: ten quantiles of the scores on a partition that the certificate does not use."""
    return np.quantile(score, SHARES)
