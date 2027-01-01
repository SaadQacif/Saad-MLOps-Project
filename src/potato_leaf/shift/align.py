"""Unsupervised alignment of feature distributions, and measures of the distance between them.

Each method fits an affine map from source to target features on unlabelled data. docs/research/theory.md
derives the maps, their assumptions and their cost.
"""

from dataclasses import dataclass

import numpy as np

METHODS = ("mean", "diagonal", "coral", "transport")


@dataclass(frozen=True)
class Affine:
    """The map x -> (x - origin) @ matrix + target. A diagonal matrix is stored as a vector."""

    origin: np.ndarray
    matrix: np.ndarray
    target: np.ndarray

    def __call__(self, x):
        centred = np.asarray(x, dtype=np.float64) - self.origin
        return (centred * self.matrix if self.matrix.ndim == 1 else centred @ self.matrix) + self.target


def covariance(x, shrinkage=None):
    """Mean and covariance, shrunk towards a multiple of the identity.

    Without a value, the intensity is the estimate of Ledoit and Wolf (2004), which needs no labels. With an
    intensity above zero the matrix is positive definite for every sample size.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("Expected at least two rows of finite features.")
    mean = x.mean(axis=0)
    centred = x - mean
    sample = centred.T @ centred / len(x)
    scale = np.trace(sample) / x.shape[1]
    if scale <= 0:
        raise ValueError("The features are constant.")
    if shrinkage is None:
        spread = ((centred**2).sum(axis=1) ** 2).mean() - (sample**2).sum()
        distance = ((sample - scale * np.eye(len(sample))) ** 2).sum()
        shrinkage = 1.0 if distance <= 0 else min(1.0, max(0.0, spread / len(x) / distance))
    if not 0 <= shrinkage <= 1:
        raise ValueError("The shrinkage intensity must lie between 0 and 1.")
    return mean, (1 - shrinkage) * sample + shrinkage * scale * np.eye(len(sample)), shrinkage


def power(matrix, exponent, floor=1e-10):
    """Power of a symmetric positive semidefinite matrix. Eigenvalues below `floor` times the largest are raised."""
    values, vectors = np.linalg.eigh((matrix + matrix.T) / 2)
    values = np.maximum(values, floor * values[-1])
    return (vectors * values**exponent) @ vectors.T


def between(before, after, method):
    """The matrix that turns the covariance `before` into `after`."""
    if method == "coral":
        return power(before, -0.5) @ power(after, 0.5)
    root, inverse = power(before, 0.5), power(before, -0.5)
    return inverse @ power(root @ after @ root, 0.5) @ inverse


def align(source, target, method, shrinkage=None):
    """Fit the map that gives the source features the first moments of the target features.

    `mean` shifts the features. `diagonal` also scales each coordinate. `coral` is the closed form of Sun, Feng and
    Saenko (2016). `transport` is the optimal transport map between two normal distributions, which reaches the same
    covariance with the smallest mean squared displacement.

    A coordinate that is constant in both samples is only shifted by the last two methods. In the product with a full
    matrix it would become a column of rounding errors, and a classifier that standardises its input would enlarge them.
    """
    if method not in METHODS:
        raise ValueError(f"Unknown method {method}.")
    origin, before, _ = covariance(source, shrinkage)
    mean, after, _ = covariance(target, shrinkage)
    if method == "mean":
        matrix = np.ones(len(origin))
    elif method == "diagonal":
        matrix = np.sqrt(np.diag(after) / np.diag(before))
    else:
        varies = (np.ptp(source, axis=0) > 0) | (np.ptp(target, axis=0) > 0)
        block = np.ix_(varies, varies)
        matrix = np.eye(len(origin))
        matrix[block] = between(before[block], after[block], method)
    return Affine(origin, matrix, mean)


def squares(a, b):
    return np.maximum((a**2).sum(axis=1)[:, None] + (b**2).sum(axis=1) - 2 * a @ b.T, 0)


def mmd_test(a, b, permutations=500, seed=0):
    """Unbiased squared maximum mean discrepancy with a Gaussian kernel, and its permutation p-value.

    The bandwidth is the median distance in the pooled sample. The p-value is valid if the rows are exchangeable
    under the hypothesis of equal distributions, so dependent photographs have to be thinned first.
    """
    pooled, n = np.concatenate([a, b]).astype(np.float64), len(a)
    distances = squares(pooled, pooled)
    kernel = np.exp(-distances / np.median(distances[np.triu_indices(len(pooled), 1)]))
    np.fill_diagonal(kernel, 0)
    m = len(b)

    def statistic(order):
        sign = np.zeros(len(pooled))
        sign[order[:n]] = 1
        own = kernel @ sign
        aa = sign @ own
        ab = own.sum() - aa
        bb = kernel.sum() - aa - 2 * ab
        return aa / (n * (n - 1)) + bb / (m * (m - 1)) - 2 * ab / (n * m)

    rng = np.random.default_rng(seed)
    value = statistic(np.arange(len(pooled)))
    larger = sum(statistic(rng.permutation(len(pooled))) >= value for _ in range(permutations))
    return float(value), (1 + larger) / (1 + permutations)


def proxy_distance(a, b, groups_a, groups_b, seed=0):
    """Proxy A-distance 2 (1 - 2 e), with e the balanced error of a linear classifier that separates the domains.

    The error is estimated by cross-validation in which a group of dependent photographs stays on one side.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    x, domain = np.concatenate([a, b]), np.repeat([0, 1], [len(a), len(b)])
    groups = np.unique([f"a{g}" for g in groups_a] + [f"b{g}" for g in groups_b], return_inverse=True)[1]
    regression = LogisticRegression(alpha=100, class_weight="balanced", tol=1e-8, max_iter=5000)
    model = make_pipeline(StandardScaler(), regression)
    folds = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    wrong = cross_val_predict(model, x, domain, groups=groups, cv=folds) != domain
    return float(max(0.0, 2 * (1 - wrong[domain == 0].mean() - wrong[domain == 1].mean())))
