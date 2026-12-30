r"""Says how unlike the training photographs a photograph is.

Every training leaf is represented by the mean direction of its photographs' embeddings. The score
of a photograph is one minus its mean cosine similarity to the k most similar training leaves. The
score becomes a p-value by counting how many training photographs scored at least as high when their
own fold of leaves was left out, so a photograph taken like the training ones is flagged at level a
with probability close to a.
"""

from dataclasses import asdict, dataclass

import numpy as np


def _directions(embeddings):
    embeddings = np.asarray(embeddings, dtype=np.float32)
    return embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)


@dataclass(frozen=True)
class Novelty:
    leaves: np.ndarray
    neighbours: np.ndarray
    calibration: np.ndarray

    def score(self, embeddings):
        similarity = _directions(embeddings) @ self.leaves.T
        k = int(self.neighbours)
        return 1 - np.partition(similarity, -k, axis=1)[:, -k:].mean(axis=1)

    def p_value(self, embeddings):
        n = len(self.calibration)
        higher = n - np.searchsorted(self.calibration, self.score(embeddings), side="left")
        return (1 + higher) / (n + 1)

    def save(self, path):
        np.savez(path, **asdict(self))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as arrays:
            return cls(**arrays)


def _fit(embeddings, leaves, neighbours):
    names, index = np.unique(leaves, return_inverse=True)
    sums = np.zeros((len(names), embeddings.shape[1]), dtype=np.float32)
    np.add.at(sums, index, _directions(embeddings))
    return Novelty(_directions(sums), np.array(neighbours), np.empty(0, dtype=np.float32))


def fit_novelty(embeddings, labels, leaves, neighbours, seed, folds=5):
    from dataclasses import replace

    from sklearn.model_selection import StratifiedGroupKFold

    scores = np.empty(len(embeddings), dtype=np.float32)
    split = StratifiedGroupKFold(folds, shuffle=True, random_state=seed)
    for train, held_out in split.split(embeddings, labels, leaves):
        scores[held_out] = _fit(embeddings[train], leaves[train], neighbours).score(embeddings[held_out])
    return replace(_fit(embeddings, leaves, neighbours), calibration=np.sort(scores))
