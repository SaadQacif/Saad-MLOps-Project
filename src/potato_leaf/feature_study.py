"""How stable the measured descriptors are, what each family contributes, and what they add to the network.

Every leaf was photographed four times, so the share of a descriptor's variance that lies between
leaves, and not between photographs of one leaf, can be measured. Accuracy comes from folds that keep
the photographs of a leaf together. The classifier's settings are fixed in params.yaml.
"""

import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from . import CLASSES
from .bets import e_value
from .classifiers import fit_linear
from .config import EMBEDDINGS, FEATURES, RESULTS, load_params
from .data import load_manifest
from .features import FAMILIES, NAMES

FOLDS = 5


def make_classifier(settings):
    return make_pipeline(StandardScaler(), SVC(C=settings["C"], gamma=settings["gamma"], class_weight="balanced"))


def reliability(values, labels, leaves):
    """Intraclass correlation of one photograph: variance between leaves of a class over the total variance."""
    frame = pd.DataFrame(values)
    frame -= frame.groupby(labels).transform("mean")
    leaf = frame.groupby(leaves)
    n, k = leaf.ngroups, len(frame) // leaf.ngroups
    between = k * (leaf.mean() ** 2).sum() / (n - len(set(labels)))
    within = ((frame - leaf.transform("mean")) ** 2).sum() / (len(frame) - n)
    return ((between - within) / (between + (k - 1) * within)).to_numpy()


class Study:
    def __init__(self):
        manifest = load_manifest()
        self.settings = load_params()
        self.labels, self.leaves = manifest.label.map(CLASSES.index).to_numpy(), manifest.leaf_id.to_numpy()
        with np.load(FEATURES) as arrays:
            if tuple(arrays["names"]) != NAMES or len(arrays["color"]) != len(manifest):
                raise RuntimeError("artifacts/features.npz does not fit the manifest or the list of descriptors.")
            self.data = {n: arrays[n].astype(np.float64) for n in arrays.files if n != "names"}
        with np.load(EMBEDDINGS) as arrays:
            self.embeddings = arrays["color"].astype(np.float64)

    def folds(self):
        for repeat in range(self.settings["evaluate"]["repeats"]):
            split = StratifiedGroupKFold(FOLDS, shuffle=True, random_state=repeat)
            yield from split.split(self.labels, self.labels, self.leaves)

    def accuracy(self, X, **changed):
        """Share of right answers with a 95% interval from resampling leaves within each class."""

        def fold(train, test):
            model = make_classifier(self.settings["classifiers"]["svm"] | changed).fit(X[train], self.labels[train])
            return test, model.predict(X[test]) == self.labels[test]

        return self.interval(self.average(fold))

    def average(self, fold):
        right = np.zeros(len(self.labels))
        with threadpool_limits(1):
            for test, outcome in Parallel(n_jobs=-1, backend="threading")(delayed(fold)(*s) for s in self.folds()):
                right[test] += outcome
        return right / self.settings["evaluate"]["repeats"]

    def interval(self, right, draws=2000):
        table = pd.DataFrame({"right": right, "label": self.labels, "leaf": self.leaves}).groupby("leaf").mean()
        rng = np.random.default_rng(0)
        groups = [g.right.to_numpy() for _, g in table.groupby("label")]
        samples = np.concatenate([g[rng.integers(0, len(g), (draws, len(g)))] for g in groups], axis=1).mean(axis=1)
        low, high = np.quantile(samples, [0.025, 0.975])
        return {k: round(float(v), 4) for k, v in (("value", right.mean()), ("low", low), ("high", high))}

    def with_network(self, X):
        """Does the network gain from the descriptors? Both together get the same kind of classifier."""
        alpha, width = self.settings["classifiers"]["linear"]["alpha"], self.embeddings.shape[1]
        # the descriptors get as much total variance as the embedding, so that the penalty treats them alike
        scaled = (X - X.mean(axis=0)) / X.std(axis=0) * np.sqrt(width / X.shape[1])

        def judge(data):
            def fold(train, test):
                head = fit_linear(data[train], self.labels[train], alpha)
                return test, head.probabilities(data[test]).argmax(axis=1) == self.labels[test]

            return pd.Series(self.average(fold)).groupby(self.leaves).mean().to_numpy()

        alone, together = judge(self.embeddings), judge(np.hstack([self.embeddings, scaled]))
        return {
            "alone": round(float(alone.mean()), 4),
            "with_descriptors": round(float(together.mean()), 4),
            "evidence_of_a_gain": float(f"{e_value(together - alone):.3g}"),
        }


def main():
    study = Study()
    X = study.data["color"]
    spread = X.std(axis=0)
    results = {
        "descriptors": {f: len(columns) for f, columns in FAMILIES.items()},
        "reliability": dict(zip(NAMES, reliability(X, study.labels, study.leaves).round(3).tolist(), strict=True)),
        # mean change of a descriptor when the photograph changes, in standard deviations over all photographs
        "shift": {
            change: {
                f: round(float((np.abs(study.data[change] - X).mean(axis=0) / spread)[columns].mean()), 3)
                for f, columns in FAMILIES.items()
            }
            for change in ("darker", "blurred", "given")
        },
        "accuracy": {},
    }
    everything = set(range(len(NAMES)))
    sets = {"all": X} | {f"only {f}": X[:, columns] for f, columns in FAMILIES.items()}
    sets |= {f"without {f}": X[:, sorted(everything - set(columns))] for f, columns in FAMILIES.items()}
    sets |= {"all, leaf cut out by the authors": study.data["given"], "oriented gradients": study.data["gradients"]}
    for name, columns in sets.items():
        results["accuracy"][name] = study.accuracy(columns)
        print(name, results["accuracy"][name], flush=True)
    results["accuracy_by_C"] = {str(C): study.accuracy(X, C=C)["value"] for C in (1, 100)}  # sensitivity only
    results["network"] = study.with_network(X)
    (RESULTS / "features.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
