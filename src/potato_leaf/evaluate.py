"""Measure the model on leaves, backgrounds and field photographs that it has not seen.

Every fold keeps the four photographs of a leaf together. The settings of every classifier are fixed
in params.yaml and never chosen from these results. Intervals come from resampling leaves, because
the photographs of one leaf are not independent.
"""

import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from threadpoolctl import threadpool_limits

from . import CLASSES
from .bets import Watch
from .config import EMBEDDINGS, EVIDENCE, FEATURES, MANIFEST, RESULTS, fingerprint, load_params, source
from .data import load_manifest
from .feature_study import make_classifier
from .head import fit_head, stack
from .novelty import fit_novelty
from .predict import checksum
from .release import CONDITIONS, Evidence
from .train import recipe

TESTS = (*CONDITIONS, "segmented")
ONE_HOT = np.eye(len(CLASSES))


def run(jobs):
    """Run the folds side by side in threads, so that they share the embeddings."""
    with threadpool_limits(1):
        return Parallel(n_jobs=-1, backend="threading")(jobs)


class Study:
    def __init__(self):
        self.params = load_params()
        manifest = load_manifest()
        self.manifest = manifest
        self.labels = manifest.label.map(CLASSES.index).to_numpy()
        self.leaves = manifest.leaf_id.to_numpy()
        with np.load(EMBEDDINGS) as arrays:
            self.data = {name: arrays[name] for name in arrays.files}
        self.field_labels = self.data.pop("field_labels")
        with np.load(FEATURES) as arrays:
            self.descriptors = {name: arrays[name] for name in (*CONDITIONS, "camera")}
            self.border = arrays["border"]

    def folds(self, repeat, by_leaf=True):
        kind = StratifiedGroupKFold if by_leaf else StratifiedKFold
        split = kind(self.params["evaluate"]["folds"], shuffle=True, random_state=repeat)
        groups = self.leaves if by_leaf else None
        return list(split.split(self.labels, self.labels, groups))

    def stretches(self):
        """Folds that hold out whole stretches of the shooting sequence, given by the camera's file numbers."""
        number = self.manifest.photo.str.extract(r"(\d+)\D*$")[0].astype(int)
        leaves = pd.DataFrame({"leaf": self.leaves, "label": self.labels, "number": number})
        leaves = leaves.groupby("leaf").agg(label=("label", "first"), number=("number", "median"))
        place = leaves.groupby("label").number.rank(method="first") - 1
        size, folds = leaves.groupby("label").label.transform("size"), self.params["evaluate"]["folds"]
        stretch = pd.Series(self.leaves).map((place * folds // size).astype(int)).to_numpy()
        return [(0, np.flatnonzero(stretch != k), np.flatnonzero(stretch == k)) for k in range(folds)]

    def evidence(self, name, recipe, probabilities):
        """Save the scores of every held-out leaf in the form that release decisions need."""
        setting = self.params["evaluate"]
        right = [(probabilities[c].argmax(axis=2) == self.labels).mean(axis=0) for c in CONDITIONS]
        frame = pd.DataFrame(dict(zip(CONDITIONS, right, strict=True)) | {"leaf": self.leaves, "label": self.labels})
        table = frame.groupby("leaf").mean()
        protocol = [
            checksum(MANIFEST),
            setting["folds"],
            setting["repeats"],
            CONDITIONS,
            source("images"),
            source("versions"),
        ]
        evidence = Evidence(
            recipe=recipe,
            protocol=fingerprint(protocol),
            leaves=table.index.to_numpy(dtype=str),
            labels=table.label.to_numpy(dtype=int),
            scores=table[list(CONDITIONS)].to_numpy(),
        )
        EVIDENCE.mkdir(parents=True, exist_ok=True)
        evidence.save(EVIDENCE / f"{name}.npz")

    def head(self, versions, train, alpha=None):
        return fit_head(*stack(self.data, versions, train, self.labels), alpha or self.params["train"]["alpha"])

    def network_fold(self, versions, tests, repeat, train, test, alpha=None):
        head = self.head(versions, train, alpha)
        return repeat, test, {t: head.probabilities(self.data[t][test]) for t in tests}

    def descriptor_fold(self, repeat, train, test):
        setting = self.params["descriptors"]
        X, y = stack(self.descriptors, setting["versions"], train, self.labels)
        model = make_classifier(setting).fit(X, y)
        return repeat, test, {c: ONE_HOT[model.predict(self.descriptors[c][test])] for c in CONDITIONS}

    def border_fold(self, repeat, train, test):
        model = RandomForestClassifier(300, random_state=repeat).fit(self.border[train], self.labels[train])
        return repeat, test, {"color": ONE_HOT[model.predict(self.border[test])]}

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


def monitor_test(study, folds, seed, unchanged=20000, changed=1000, streams=40):
    """Follow streams of photographs of unseen leaves, with and without a change, through the monitor.

    Each stream belongs to one fold and draws one photograph of a random held-out leaf at a time.
    """
    setting, level = study.params["monitor"], study.params["novelty"]["false_alarm"]
    names = ("color", "rotated", "darker", "blurred", "swapped_test", "field")
    flagged = {n: round(float(np.mean(np.concatenate([p[n] for *_, p in folds]) < level)), 4) for n in names}
    rng = np.random.default_rng(seed)

    def follow(name, share, length):
        """Alarms of each fold's streams, and the number of photographs until each stream's first alarm."""
        draws = []
        for _, test, p in folds:
            photographs = np.argsort(study.leaves[test], kind="stable").reshape(-1, 4)
            size = (length, streams)
            pick = photographs[rng.integers(0, len(photographs), size), rng.integers(0, 4, size)]
            other = rng.choice(p["field"], size) if name == "field" else p[name][pick]
            draws.append(np.where(rng.random(size) < share, other, p["color"][pick]))
        draws = np.concatenate(draws, axis=1)
        watch = Watch(setting["mean_run"], draws.shape[1])
        alarms = np.array([watch.add(row) for row in draws])
        first = np.where(alarms.any(axis=0), alarms.argmax(axis=0) + 1, np.inf)
        return alarms.sum(axis=0).reshape(len(folds), streams).mean(axis=1), first

    quiet, _ = follow("color", 0.0, unchanged)
    per = 10000 / unchanged
    result = {
        "level": level,
        "flagged": flagged,
        "mean_run": setting["mean_run"],
        "false_alarms_per_10000": round(float(quiet.mean() * per), 3),
        "false_alarms_per_10000_worst_fold": round(float(quiet.max() * per), 3),
        "changes": {},
    }
    for name in names[1:]:
        for share in (1.0, 0.25, 0.1) if name == "field" else (1.0, 0.25):
            _, first = follow(name, share, changed)
            entry = {q: float(np.quantile(first, v, method="higher")) for q, v in (("median", 0.5), ("p90", 0.9))}
            entry = {k: v if np.isfinite(v) else None for k, v in entry.items()}
            within = {f"within_{n}": round(float(np.mean(first <= n)), 4) for n in (32, 100, changed)}
            result["changes"][name if share == 1 else f"{name}, {share:.0%}"] = entry | within
    return result


def main():
    study = Study()
    setting = study.params["evaluate"]
    draws, seed, repeats = setting["bootstrap"], setting["seed"], range(setting["repeats"])
    released = study.params["train"]["versions"]
    all_folds = [(r, *fold) for r in repeats for fold in study.folds(r)]
    mixed_folds = [(r, *fold) for r in repeats for fold in study.folds(r, by_leaf=False)]
    recipes = {
        "network, all versions": ("released", released, None),
        "network, color only": ("color_only", ["color"], None),
        "network, no camera changes": ("no_camera", [v for v in released if v != "camera"], None),
        "network, stronger penalty": ("stronger_penalty", released, 1000),
    }

    runs = {
        name: [delayed(study.network_fold)(versions, TESTS, *f, alpha) for f in all_folds]
        for name, (_, versions, alpha) in recipes.items()
    }
    runs |= {
        "network, leaves mixed": [delayed(study.network_fold)(released, ["color"], *f) for f in mixed_folds],
        "descriptors": [delayed(study.descriptor_fold)(*f) for f in all_folds],
        "border pixels": [delayed(study.border_fold)(*f) for f in all_folds],
    }
    results = {"photographs": len(study.labels), "leaves": len(set(study.leaves)), "models": {}}
    kept = {}
    for name, jobs in runs.items():
        kept[name] = study.collect(jobs)
        if name in recipes:
            file, versions, alpha = recipes[name]
            study.evidence(file, recipe(study.params, versions, alpha), kept[name])
        if name == "descriptors":
            described = fingerprint([study.params["descriptors"], source("features")])
            study.evidence("descriptors", described, kept[name])
        results["models"][name] = {
            test: summarise(p, study.labels, study.leaves, draws, seed) for test, p in kept[name].items()
        }
        print(name, {t: r["accuracy"]["value"] for t, r in results["models"][name].items()}, flush=True)

    jobs = [delayed(study.network_fold)(released, ["color"], *f) for f in study.stretches()]
    results["unseen_stretches"] = summarise(study.collect(jobs)["color"][:1], study.labels, study.leaves, draws, seed)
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
    results["monitor"] = monitor_test(study, folds, seed)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "evaluation.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in results.items() if k != "models"}, indent=1))


if __name__ == "__main__":
    main()
