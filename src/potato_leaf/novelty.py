r"""Says how unlike the training photographs a photograph is.

The training leaves are split at random into two halves. Every leaf of the first half is represented by the
mean direction of its photographs' embeddings, and the score of a photograph is one minus its mean cosine
similarity to the k most similar of them. One photograph of every leaf in the second half is scored in the
same way. Since these leaves had no part in the first step, their scores and the score of a photograph of a
new leaf from the same source are independent draws from one distribution.

Two numbers follow from the scores. `p_value` counts how many of them are at least as high, and flags a new
photograph at level a with probability at most a, on average over the draw of the leaves. `bound` is larger
and holds more: with the given confidence, it is a valid p-value for all photographs that will ever come,
given the leaves at hand. The monitor needs that, because it uses the same leaves again and again.
docs/statistics.md has the proof.
"""

from dataclasses import asdict, dataclass
from functools import lru_cache

import numpy as np


def _directions(embeddings):
    embeddings = np.asarray(embeddings, dtype=np.float32)
    return embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)


def chance_below(bounds):
    """Probability that the i-th smallest of n uniform numbers is at most bounds[i] for every i.

    The numbers are the jumps of a Poisson process that has n jumps by time 1. Its count has to be at least i
    at time bounds[i], and the recursion follows the distribution of the count from one bound to the next.
    """
    from scipy.stats import poisson

    n, before = len(bounds), 0.0
    count = np.eye(1, n + 1)[0]
    for i, now in enumerate(bounds, 1):
        count = np.convolve(count, poisson.pmf(np.arange(n + 1), n * (now - before)))[: n + 1]
        count[:i] = 0
        before = now
    return float(count[n] * np.exp(-n * (1 - before)) / poisson.pmf(n, n))


@lru_cache
def simultaneous_bounds(n, confidence):
    """Upper bounds for the n order statistics of uniform numbers that hold together with this probability.

    Each bound is the same quantile of its order statistic, and that quantile is found by bisection.
    """
    from scipy.stats import beta

    rank = np.arange(1, n + 1)
    low, high = (1 - confidence) / n, 1 - confidence  # error of a single bound: surely enough, surely too much
    for _ in range(40):
        middle = np.sqrt(low * high)
        good = chance_below(beta.isf(middle, rank, n + 1 - rank)) >= confidence
        low, high = (middle, high) if good else (low, middle)
    return beta.isf(low, rank, n + 1 - rank)


@dataclass(frozen=True)
class Novelty:
    leaves: np.ndarray  # one direction for each leaf of the first half
    neighbours: np.ndarray
    calibration: np.ndarray  # sorted scores, one for each leaf of the second half
    bounds: np.ndarray

    def score(self, embeddings):
        similarity = _directions(embeddings) @ self.leaves.T
        k = int(self.neighbours)
        return 1 - np.partition(similarity, -k, axis=1)[:, -k:].mean(axis=1)

    def higher(self, embeddings):
        """How many calibration scores are at least as high as that of each photograph."""
        return len(self.calibration) - np.searchsorted(self.calibration, self.score(embeddings), side="left")

    def p_value(self, embeddings):
        return (1 + self.higher(embeddings)) / (len(self.calibration) + 1)

    def bound(self, embeddings):
        return np.append(self.bounds, 1.0)[self.higher(embeddings)]

    def save(self, path):
        np.savez(path, **asdict(self))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as arrays:
            return cls(**arrays)


def fit_novelty(embeddings, leaves, setting, seed):
    names, index = np.unique(leaves, return_inverse=True)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(names))
    first, second = np.sort(order[: len(names) // 2]), np.sort(order[len(names) // 2 :])
    sums = np.zeros((len(names), embeddings.shape[1]), dtype=np.float32)
    np.add.at(sums, index, _directions(embeddings))
    chosen = [rng.choice(np.flatnonzero(index == leaf)) for leaf in second]
    bounds = simultaneous_bounds(len(second), setting["confidence"])
    model = Novelty(_directions(sums[first]), np.array(setting["neighbours"]), np.empty(0, np.float32), bounds)
    return Novelty(model.leaves, model.neighbours, np.sort(model.score(embeddings[chosen])), bounds)
