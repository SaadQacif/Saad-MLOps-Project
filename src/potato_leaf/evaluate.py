"""Measure the model on leaves, backgrounds and field photographs that it has not seen.

Every fold keeps the four photographs of a leaf together. The network's classifier has one setting,
fixed in params.yaml, and the baselines choose theirs inside the training folds. Intervals come from
resampling leaves, because the photographs of one leaf are not independent.
"""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from . import CLASSES
from .config import EMBEDDINGS, RESULTS, load_params
from .data import load_manifest, photo_path
from .features import border_pixels, describe
from .head import fit_head, stack
from .monitor import check
from .novelty import fit_novelty

TESTS = ("color", "segmented", "swapped_test", "rotated", "darker", "blurred")


def measure(job):
    function, path = job
    with Image.open(path) as image:
        return function(image)


def run(jobs):
    """Run the folds side by side in threads, so that they share the embeddings."""
    with threadpool_limits(1):
        return Parallel(n_jobs=-1, backend="threading")(jobs)


class Study:
    def __init__(self):
        self.params = load_params()
        manifest = load_manifest()
        self.labels = manifest.label.map(CLASSES.index).to_numpy()
        self.leaves = manifest.leaf_id.to_numpy()
        with np.load(EMBEDDINGS) as arrays:
            self.data = {name: arrays[name] for name in arrays.files}
        self.field_labels = self.data.pop("field_labels")
        rows = list(manifest.itertuples())
        with ProcessPoolExecutor() as pool:
            jobs = [(describe, photo_path(r, "segmented")) for r in rows]
            jobs += [(border_pixels, photo_path(r, "color")) for r in rows]
            values = list(pool.map(measure, jobs, chunksize=32))
        self.descriptors, self.border = np.stack(values[: len(rows)]), np.stack(values[len(rows) :])

    def folds(self, repeat, by_leaf=True):
        kind = StratifiedGroupKFold if by_leaf else StratifiedKFold
        split = kind(self.params["evaluate"]["folds"], shuffle=True, random_state=repeat)
        groups = self.leaves if by_leaf else None
        return list(split.split(self.labels, self.labels, groups))

    def head(self, versions, train, alpha=None):
        return fit_head(*stack(self.data, versions, train, self.labels), alpha or self.params["train"]["alpha"])

    def network_fold(self, versions, tests, repeat, train, test, alpha=None):
        head = self.head(versions, train, alpha)
        return repeat, test, {t: head.probabilities(self.data[t][test]) for t in tests}

    def baseline_fold(self, name, repeat, train, test):
        if name == "descriptors":
            X = self.descriptors
            inner = StratifiedGroupKFold(3, shuffle=True, random_state=repeat)
            grid = {"svc__C": [1, 3, 10, 30], "svc__gamma": [0.01, 0.03, 0.1]}
            model = GridSearchCV(make_pipeline(StandardScaler(), SVC()), grid, cv=inner)
            model.fit(X[train], self.labels[train], groups=self.leaves[train])
        else:
            X = self.border
            model = RandomForestClassifier(300, random_state=repeat).fit(X[train], self.labels[train])
        return repeat, test, {"color": np.eye(len(CLASSES))[model.predict(X[test])]}

    def novelty_fold(self, repeat, train, test):
        setting = self.params["novelty"]
        model = fit_novelty(
            self.data["color"][train], self.labels[train], self.leaves[train], setting["neighbours"], repeat
        )
        values = {t: model.p_value(self.data[t][test]) for t in TESTS}
        return repeat, test, values | {"field": model.p_value(self.data["field"])}

    def collect(self, jobs):
        """Run the folds and return one array of shape (repeats, photographs, classes) per test set."""
        out = {}
        for repeat, test, results in run(jobs):
            for name, p in results.items():
                shape = (self.params["evaluate"]["repeats"], len(self.labels), len(CLASSES))
                out.setdefault(name, np.zeros(shape))[repeat, test] = p
        return out


def leaf_scores(correct, labels, leaves):
    """Mean score of each leaf over its photographs and the repeats, grouped by class."""
    frame = pd.DataFrame({"score": correct.mean(axis=0), "label": labels, "leaf": leaves})
    return [g.groupby("leaf").score.mean().to_numpy() for _, g in frame.groupby("label")]


def summarise(probabilities, labels, leaves, draws, seed):
    """Accuracy, recall of each class and balanced accuracy, with 95% intervals over leaves."""
    correct = probabilities.argmax(axis=2) == labels
    groups = leaf_scores(correct, labels, leaves)
    share = np.bincount(labels) / len(labels)
    rng = np.random.default_rng(seed)
    boot = np.stack([g[rng.integers(0, len(g), (draws, len(g)))].mean(axis=1) for g in groups], axis=1)
    recall = np.array([g.mean() for g in groups])

    def entry(value, sample):
        low, high = np.quantile(sample, [0.025, 0.975])
        return {"value": round(float(value), 4), "low": round(float(low), 4), "high": round(float(high), 4)}

    result = {
        "accuracy": entry(recall @ share, boot @ share),
        "balanced_accuracy": entry(recall.mean(), boot.mean(axis=1)),
    }
    return result | {f"{c}_recall": entry(recall[i], boot[:, i]) for i, c in enumerate(CLASSES)}


def calibration_error(probabilities, labels, bins=15):
    p = probabilities.reshape(-1, probabilities.shape[-1])
    y = np.tile(labels, len(probabilities))
    confidence, correct = p.max(axis=1), p.argmax(axis=1) == y
    group = np.minimum((confidence * bins).astype(int), bins - 1)
    gaps = [abs((confidence - correct)[group == b].sum()) for b in range(bins)]
    return round(float(sum(gaps) / len(y)), 4)


def field_test(study, versions, draws, seed):
    """Apply the model fitted on all PlantVillage leaves to the PlantDoc photographs."""
    head = study.head(versions, np.arange(len(study.labels)))
    p, y = head.probabilities(study.data["field"]), study.field_labels
    late = p[:, 1] / (p[:, 0] + p[:, 1])
    rng = np.random.default_rng(seed)
    out = {"photographs": len(y), "predicted": np.bincount(p.argmax(axis=1), minlength=3).tolist()}
    samples = rng.integers(0, len(y), (draws, len(y)))
    for name, f in {
        "accuracy": lambda i: np.mean(p[i].argmax(axis=1) == y[i]),
        "early_against_late_auc": lambda i: roc_auc_score(y[i], late[i]),
    }.items():
        low, high = np.quantile([f(i) for i in samples], [0.025, 0.975])
        out[name] = {
            "value": round(float(f(np.arange(len(y)))), 4),
            "low": round(low, 4),
            "high": round(high, 4),
        }
    return out


def monitor_test(study, folds, draws, seed):
    """How often the novelty flag and the window check fire with and without a change."""
    values = {}
    for _, test, result in folds:
        for name, p in result.items():
            values.setdefault(name, []).append((test, p))
    level, setting = study.params["novelty"]["false_alarm"], study.params["monitor"]
    flagged = {n: round(float(np.mean(np.concatenate([p for _, p in v]) < level)), 4) for n, v in values.items()}

    rng = np.random.default_rng(seed)
    alarms = {}
    for name in ("color", "darker", "blurred", "rotated", "swapped_test", "field"):
        for share in (1.0,) if name == "color" else (0.25, 1.0):
            fired = 0
            for _ in range(draws):
                k = rng.integers(len(folds))
                test, usual = values["color"][k]
                # one photograph from each of `window` different unseen leaves
                order = rng.permutation(len(test))
                _, first = np.unique(study.leaves[test][order], return_index=True)
                pick = order[rng.permutation(first)[: setting["window"]]]
                window = usual[pick].copy()
                changed = rng.random(len(pick)) < share
                source = values[name][k][1]
                window[changed] = rng.choice(source, changed.sum()) if name == "field" else source[pick][changed]
                fired += check(window, setting["alpha"])["alarm"]
            alarms[name if share == 1.0 else f"{name}_quarter"] = round(fired / draws, 4)
    return {
        "level": level,
        "flagged": flagged,
        "window": setting["window"],
        "alpha": setting["alpha"],
        "alarms": alarms,
    }


def main():
    study = Study()
    setting = study.params["evaluate"]
    draws, seed, repeats = setting["bootstrap"], setting["seed"], range(setting["repeats"])
    released = study.params["train"]["versions"]
    all_folds = [(r, *fold) for r in repeats for fold in study.folds(r)]
    mixed_folds = [(r, *fold) for r in repeats for fold in study.folds(r, by_leaf=False)]

    runs = {
        "network, all versions": [delayed(study.network_fold)(released, TESTS, *f) for f in all_folds],
        "network, color only": [delayed(study.network_fold)(["color"], TESTS, *f) for f in all_folds],
        "network, leaves mixed": [delayed(study.network_fold)(released, ["color"], *f) for f in mixed_folds],
        "descriptors": [delayed(study.baseline_fold)("descriptors", *f) for f in all_folds],
        "border pixels": [delayed(study.baseline_fold)("border", *f) for f in all_folds],
    }
    results = {"photographs": len(study.labels), "leaves": len(set(study.leaves)), "models": {}}
    kept = {}
    for name, jobs in runs.items():
        kept[name] = study.collect(jobs)
        results["models"][name] = {
            test: summarise(p, study.labels, study.leaves, draws, seed) for test, p in kept[name].items()
        }
        print(name, {t: r["accuracy"]["value"] for t, r in results["models"][name].items()}, flush=True)
    first = [f for f in all_folds if f[0] == 0]
    results["accuracy_by_alpha"] = {}
    for alpha in setting["alpha"]:
        p = study.collect([delayed(study.network_fold)(released, ["color"], *f, alpha) for f in first])["color"][0]
        results["accuracy_by_alpha"][str(alpha)] = round(float(np.mean(p.argmax(axis=1) == study.labels)), 4)
    best = kept["network, all versions"]["color"]
    results["calibration_error"] = calibration_error(best, study.labels)
    votes = best.argmax(axis=2)
    results["confusion"] = [
        [round(float(np.mean(votes[:, study.labels == t] == p) * np.sum(study.labels == t)), 1) for p in range(3)]
        for t in range(3)
    ]
    results["field"] = {
        n: field_test(study, v, draws, seed)
        for n, v in {"network, all versions": released, "network, color only": ["color"]}.items()
    }
    folds = run(delayed(study.novelty_fold)(*f) for f in all_folds)
    results["monitor"] = monitor_test(study, folds, draws, seed)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "evaluation.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {k: results[k] for k in ("accuracy_by_alpha", "calibration_error", "confusion", "field", "monitor")},
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
