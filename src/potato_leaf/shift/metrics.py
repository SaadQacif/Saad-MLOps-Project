"""Measures of a classifier's predictions, and comparisons that respect groups of dependent photographs."""

import numpy as np

BINS = 15


def balanced_accuracy(p, labels):
    """Mean recall of the classes that occur. It does not depend on the class shares, so label shift leaves it alone."""
    right = p.argmax(axis=1) == labels
    return float(np.mean([right[labels == c].mean() for c in np.unique(labels)]))


def calibration_error(p, labels, bins=BINS):
    """Expected calibration error of the predicted class, over bins that hold equal numbers of photographs."""
    stated, right = p.max(axis=1), p.argmax(axis=1) == labels
    parts = np.array_split(np.argsort(stated, kind="stable"), min(bins, len(labels)))
    return float(sum(len(b) * abs(stated[b].mean() - right[b].mean()) for b in parts) / len(labels))


def report(p, labels):
    """All measures of the protocol for one set of probabilities."""
    p, labels = np.asarray(p, dtype=np.float64), np.asarray(labels)
    k = p.shape[1]
    confusion = np.zeros((k, k), dtype=int)
    np.add.at(confusion, (labels, p.argmax(axis=1)), 1)
    found, named, right = confusion.sum(axis=1), confusion.sum(axis=0), np.diag(confusion)
    recall = np.divide(right, found, out=np.full(k, np.nan), where=found > 0)
    precision = np.divide(right, named, out=np.zeros(k), where=named > 0)
    f1 = 2 * right / np.maximum(found + named, 1)
    truth = np.eye(k)[labels]
    return {
        "photographs": len(labels),
        "balanced_accuracy": balanced_accuracy(p, labels),
        "accuracy": float(right.sum() / len(labels)),
        "macro_f1": float(f1[found > 0].mean()),
        "recall": [None if np.isnan(v) else float(v) for v in recall],
        "precision": [float(v) for v in precision],
        "confusion": confusion.tolist(),
        "log_loss": float(-np.log(np.maximum(p[np.arange(len(labels)), labels], 1e-12)).mean()),
        "brier": float(((p - truth) ** 2).sum(axis=1).mean()),
        "calibration_error": calibration_error(p, labels),
        "mean_confidence": float(p.max(axis=1).mean()),
    }


def temperature(logits, labels):
    """The temperature that minimises the log loss, found by golden section search on its logarithm."""
    from scipy.optimize import minimize_scalar

    def loss(log_t):
        z = logits / np.exp(log_t)
        z = z - z.max(axis=1, keepdims=True)
        return float(np.mean(np.log(np.exp(z).sum(axis=1)) - z[np.arange(len(labels)), labels]))

    return float(np.exp(minimize_scalar(loss, bounds=(-3, 6), method="bounded").x))


def multiplicities(index, labels, count, seed):
    """How often each group occurs in `count` bootstrap samples of whole groups, one row per sample.

    Groups are drawn within strata given by their most frequent class, so no class disappears from a sample.
    """
    votes = np.zeros((index.max() + 1, labels.max() + 1), dtype=int)
    np.add.at(votes, (index, labels), 1)
    strata, rng = votes.argmax(axis=1), np.random.default_rng(seed)
    found = np.empty((count, len(votes)))
    for stratum in np.unique(strata):
        members = np.flatnonzero(strata == stratum)
        found[:, members] = rng.multinomial(len(members), np.full(len(members), 1 / len(members)), size=count)
    return found


def class_means(values, labels):
    """Mean of `values` in each class, averaged over the classes that occur."""
    totals = np.bincount(labels)
    present = totals > 0
    return float((np.bincount(labels, values)[present] / totals[present]).mean())


def resampled(values, labels, groups, count, seed):
    """The mean over the classes of `values` in bootstrap samples of whole groups."""
    index = np.unique(groups, return_inverse=True)[1]
    weight = multiplicities(index, labels, count, seed)
    size, total = np.zeros((2, index.max() + 1, labels.max() + 1))
    np.add.at(size, (index, labels), 1)
    np.add.at(total, (index, labels), values)
    present = size.sum(axis=0) > 0
    return ((weight @ total)[:, present] / (weight @ size)[:, present]).mean(axis=1)


def compare(right_new, right_old, labels, groups, count=10_000, seed=0):
    """Difference of two balanced accuracies on the same photographs, with an interval and a p-value.

    The interval comes from resampling groups. The p-value comes from exchanging the two classifiers within random
    groups, which is an exact test of the hypothesis that they are exchangeable within every group.
    """
    labels, difference = np.asarray(labels), np.asarray(right_new, float) - np.asarray(right_old, float)
    value = class_means(difference, labels)
    sampled = resampled(difference, labels, groups, min(count, 2000), seed)
    names, index = np.unique(groups, return_inverse=True)
    share = 1 / (np.bincount(labels)[labels] * len(np.unique(labels)))
    parts = np.bincount(index, difference * share)
    signs = np.random.default_rng(seed).choice([-1.0, 1.0], (count, len(names)))
    larger = np.sum(np.abs(signs @ parts) >= abs(value) - 1e-12)
    return {
        "difference": value,
        "low": float(np.quantile(sampled, 0.025)),
        "high": float(np.quantile(sampled, 0.975)),
        "p": float((1 + larger) / (1 + count)),
        "groups": len(names),
    }


def interval(right, labels, groups, count=2000, seed=0):
    """A balanced accuracy with a 95% interval from resampling groups."""
    labels, right = np.asarray(labels), np.asarray(right, float)
    sampled = resampled(right, labels, groups, count, seed)
    return {
        "value": class_means(right, labels),
        "low": float(np.quantile(sampled, 0.025)),
        "high": float(np.quantile(sampled, 0.975)),
    }


def holm(p):
    """p-values adjusted by Holm's method, which controls the probability of any false rejection."""
    names = sorted(p, key=p.get)
    adjusted, largest = {}, 0.0
    for rank, name in enumerate(names):
        largest = max(largest, min(1.0, (len(names) - rank) * p[name]))
        adjusted[name] = largest
    return adjusted
