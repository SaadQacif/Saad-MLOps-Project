"""The classifier on top of the embeddings: multinomial logistic regression.

scikit-learn fits it. The result is four plain arrays, so serving needs neither scikit-learn nor a
pickle file.
"""

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class Head:
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    bias: np.ndarray

    def probabilities(self, embeddings):
        scores = (np.asarray(embeddings, dtype=np.float64) - self.mean) / self.scale @ self.weights + self.bias
        scores -= scores.max(axis=1, keepdims=True)
        exponentials = np.exp(scores)
        return exponentials / exponentials.sum(axis=1, keepdims=True)

    def save(self, path):
        np.savez(path, **asdict(self))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as arrays:
            return cls(**arrays)


def fit_head(embeddings, labels, alpha):
    """Fit with class weights, because healthy leaves are 7% of the photographs."""
    from sklearn.linear_model import LogisticRegression

    embeddings = np.asarray(embeddings, dtype=np.float64)
    mean, scale = embeddings.mean(axis=0), embeddings.std(axis=0)
    scale[scale == 0] = 1.0
    model = LogisticRegression(alpha=alpha, class_weight="balanced", max_iter=5000)
    model.fit((embeddings - mean) / scale, labels)
    return Head(mean, scale, model.coef_.T, model.intercept_)


def stack(data, versions, index, labels):
    """Embeddings of the chosen photographs in every training version, with their labels."""
    return np.concatenate([data[v][index] for v in versions]), np.tile(labels[index], len(versions))
