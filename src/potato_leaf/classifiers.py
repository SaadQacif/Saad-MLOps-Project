"""The classifiers that turn the numbers measured on a photograph into probabilities.

Four kinds are trained in the same way: a linear one, which is multinomial logistic regression, a support
vector machine, a multilayer perceptron and a random forest. They read the embeddings of the network or the
measured descriptors. scikit-learn fits them. The result is a set of plain arrays, so serving needs neither
scikit-learn nor a pickle file, and web/model.js can run the same classifiers in a browser.
"""

import warnings
from dataclasses import dataclass, fields

import numpy as np

COMPONENTS = 64  # the last three kinds see wide inputs through this many principal components


def softmax(scores):
    scores = scores - scores.max(axis=1, keepdims=True)
    exponentials = np.exp(scores)
    return exponentials / exponentials.sum(axis=1, keepdims=True)


@dataclass(frozen=True)
class Classifier:
    def arrays(self):
        return {f.name: getattr(self, f.name) for f in fields(self)}

    def save(self, path):
        np.savez(path, kind=self.kind, **self.arrays())

    @staticmethod
    def load(path):
        with np.load(path, allow_pickle=False) as arrays:
            values = {name: arrays[name] for name in arrays.files}
        return KINDS[str(values.pop("kind"))](**values)


@dataclass(frozen=True)
class Linear(Classifier):
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    bias: np.ndarray
    kind = "linear"

    def probabilities(self, x):
        return softmax((np.asarray(x, dtype=np.float64) - self.mean) / self.scale @ self.weights + self.bias)


@dataclass(frozen=True)
class Reduced(Classifier):
    """Standardises the input and projects it on its principal components."""

    mean: np.ndarray
    axes: np.ndarray

    def reduce(self, x):
        return (np.asarray(x, dtype=np.float64) - self.mean) @ self.axes


@dataclass(frozen=True)
class Machine(Reduced):
    """Support vector machine with a Gaussian kernel. A small linear model turns its margins into probabilities."""

    vectors: np.ndarray
    duals: np.ndarray  # one column for each pair of classes, with the zeros written out
    offsets: np.ndarray
    gamma: np.ndarray
    weights: np.ndarray
    bias: np.ndarray
    kind = "svm"

    def margins(self, x):
        z, vectors = self.reduce(x), self.vectors.astype(np.float64)
        squares = (z**2).sum(axis=1)[:, None] + (vectors**2).sum(axis=1) - 2 * z @ vectors.T
        return np.exp(-self.gamma * np.maximum(squares, 0)) @ self.duals + self.offsets

    def probabilities(self, x):
        return softmax(self.margins(x) @ self.weights + self.bias)


@dataclass(frozen=True)
class Perceptron(Reduced):
    weights1: np.ndarray
    bias1: np.ndarray
    weights2: np.ndarray
    bias2: np.ndarray
    kind = "mlp"

    def probabilities(self, x):
        hidden = np.maximum(self.reduce(x) @ self.weights1 + self.bias1, 0)
        return softmax(hidden @ self.weights2 + self.bias2)


@dataclass(frozen=True)
class Forest(Reduced):
    """All trees in one list of nodes. The children of a leaf are the leaf itself."""

    roots: np.ndarray
    feature: np.ndarray
    threshold: np.ndarray
    left: np.ndarray
    right: np.ndarray
    shares: np.ndarray
    kind = "forest"

    def probabilities(self, x):
        z = self.reduce(x).astype(np.float32)
        node = np.tile(self.roots, (len(z), 1))
        while True:
            goes_left = np.take_along_axis(z, self.feature[node], axis=1) <= self.threshold[node]
            following = np.where(goes_left, self.left[node], self.right[node])
            if np.array_equal(following, node):
                return self.shares[node].astype(np.float64).mean(axis=1)
            node = following


KINDS = {c.kind: c for c in (Linear, Machine, Perceptron, Forest)}


# Training ---------------------------------------------------------------------------------------


# Newton steps reach the minimum of the convex objective up to rounding. The default settings of scikit-learn stop so
# early that the answers for unfamiliar photographs depend on the processor.
NEWTON = {"solver": "newton-cg", "tol": 1e-8, "max_iter": 1000}


def fit_linear(x, labels, alpha):
    """Fit with class weights, because healthy leaves are 7% of the photographs."""
    from sklearn.linear_model import LogisticRegression

    x = np.asarray(x, dtype=np.float64)
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale == 0] = 1.0
    model = LogisticRegression(alpha=alpha, class_weight="balanced", **NEWTON)
    model.fit((x - mean) / scale, labels)
    return Linear(mean, scale, model.coef_.T, model.intercept_)


def projection(x):
    """Mean and axes of the standardised input. A narrow input keeps all its columns."""
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale == 0] = 1.0
    if x.shape[1] <= COMPONENTS:
        return mean, np.diag(1 / scale)
    axes = np.linalg.eigh(np.corrcoef(((x - mean) / scale).T))[1][:, ::-1][:, :COMPONENTS]
    axes *= np.sign(axes[np.abs(axes).argmax(axis=0), np.arange(COMPONENTS)])
    return mean, axes / scale[:, None]


def pair_duals(model):
    """scikit-learn packs the dual coefficients of the pairs (0, 1), (0, 2), (1, 2). Write them out."""
    ends = np.cumsum(model.n_support_)
    owner = np.searchsorted(ends, np.arange(ends[-1]), side="right")
    duals = np.zeros((ends[-1], 3))
    for column, (i, j) in enumerate(((0, 1), (0, 2), (1, 2))):
        duals[owner == i, column] = model.dual_coef_[j - 1, owner == i]
        duals[owner == j, column] = model.dual_coef_[i, owner == j]
    return duals


def fit_svm(z, labels, groups, reduce, setting, seed):
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.svm import SVC

    def machine(rows):
        model = SVC(C=setting["C"], gamma=setting["gamma"], class_weight="balanced").fit(z[rows], labels[rows])
        size, single = model.support_vectors_.shape[1], np.float32
        plain = (model.support_vectors_.astype(single), pair_duals(model), model.intercept_, np.array(model._gamma))
        return Machine(np.zeros(size), np.eye(size), *plain, np.eye(3), np.zeros(3))

    # the margins of leaves that the machine has not seen teach what a margin is worth
    margins = np.empty((len(z), 3))
    for train, test in StratifiedGroupKFold(3, shuffle=True, random_state=seed).split(z, labels, groups):
        margins[test] = machine(train).margins(z[test])
    worth, final = fit_linear(margins, labels, 1.0), machine(np.arange(len(z)))
    weights = worth.weights / worth.scale[:, None]
    return Machine(
        *reduce, final.vectors, final.duals, final.offsets, final.gamma, weights, worth.bias - worth.mean @ weights
    )


def fit_mlp(z, labels, groups, reduce, setting, seed):
    from sklearn.neural_network import MLPClassifier
    from sklearn.utils.class_weight import compute_sample_weight

    model = MLPClassifier(
        (setting["hidden"],), alpha=setting["alpha"], max_iter=setting["epochs"], tol=0, random_state=seed
    )
    # the number of epochs is fixed, so there is no convergence to wait for
    warnings.filterwarnings("ignore", "Stochastic Optimizer", module="sklearn")
    model.fit(z, labels, compute_sample_weight("balanced", labels))
    (first, second), (bias1, bias2) = model.coefs_, model.intercepts_
    return Perceptron(*reduce, first, bias1, second, bias2)


def fit_forest(z, labels, groups, reduce, setting, seed):
    from sklearn.ensemble import RandomForestClassifier

    model = RandomForestClassifier(
        setting["trees"], min_samples_leaf=setting["leaf"], class_weight="balanced", random_state=seed
    ).fit(z.astype(np.float32), labels)
    trees = [estimator.tree_ for estimator in model.estimators_]
    roots = np.cumsum([0] + [t.node_count for t in trees[:-1]])
    parts = {name: [] for name in ("feature", "threshold", "left", "right", "shares")}
    for root, tree in zip(roots, trees, strict=True):
        itself, leaf = np.arange(tree.node_count), tree.children_left < 0
        parts["feature"].append(np.where(leaf, 0, tree.feature))
        parts["threshold"].append(np.where(leaf, 0, tree.threshold))
        parts["left"].append(root + np.where(leaf, itself, tree.children_left))
        parts["right"].append(root + np.where(leaf, itself, tree.children_right))
        parts["shares"].append(tree.value[:, 0] / tree.value[:, 0].sum(axis=1, keepdims=True))
    types = {"feature": np.int32, "threshold": np.float64, "left": np.int32, "right": np.int32, "shares": np.float32}
    return Forest(*reduce, roots.astype(np.int32), **{k: np.concatenate(v).astype(types[k]) for k, v in parts.items()})


def fit(kind, x, labels, groups, settings, seed=0):
    """Fit one kind of classifier. `groups` names the leaf of each row, `settings` comes from params.yaml."""
    if kind == "linear":
        return fit_linear(x, labels, settings["linear"]["alpha"])
    x = np.asarray(x, dtype=np.float64)
    mean, axes = projection(x)
    other = {"svm": fit_svm, "mlp": fit_mlp, "forest": fit_forest}[kind]
    return other((x - mean) @ axes, labels, groups, (mean, axes), settings[kind], seed)


def stack(data, versions, index, *columns):
    """The chosen photographs in every training version, with their labels and any other column."""
    return np.concatenate([data[v][index] for v in versions]), *(np.tile(c[index], len(versions)) for c in columns)
