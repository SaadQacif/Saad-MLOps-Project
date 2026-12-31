"""Apply the release rules to real training recipes, and simulate how often they err.

The first simulation draws leaves with replacement from the held-out scores of the released recipe and gives
the new model a known loss or gain, so the right decision is known. There the leaves are independent, as the
theorem behind the rules demands.

The second one asks what cross-validation does to the theorem. It draws whole data sets from a distribution
that is fitted to the embeddings, trains two recipes on each with the protocol of the evaluation, and counts
how often a check passes for a loss that is exactly the forbidden one.
"""

import json
from itertools import permutations

import numpy as np
from joblib import Parallel, delayed

from . import CLASSES
from .bets import e_value
from .classifiers import fit_linear
from .config import EMBEDDINGS, EVIDENCE, RESULTS, load_params
from .data import load_manifest
from .recipes import recipes
from .release import CONDITIONS, Evidence, decide, evidence_needed, views

RUNS = 2000
DATA_SETS = 500  # for each check in the simulation of cross-validation
# The weaker recipe there reads this many components. The loss that follows is close to the limit in params.yaml.
WEAKER = {"accuracy": 8, "recall, healthy": 4}
SECOND = 2  # the first proposal on a set of leaves releases the first model, and the second one may replace it


class World:
    """A pair of models that are equally good, from which a new model with a known defect is made."""

    def __init__(self, a, b, rules):
        self.a, self.b, self.rules = a, b, rules
        self.groups = [np.flatnonzero(a.labels == c) for c in range(len(CLASSES))]
        self.average = self.evidence(a.labels, (a.scores + b.scores) / 2)

    def pair(self, rng):
        """Draw leaves. Swapping the two models at random on each leaf makes them equally good."""
        pick = np.concatenate([rng.choice(g, len(g)) for g in self.groups])
        swap = (rng.random(len(pick)) < 0.5)[:, None]
        a, b = self.a.scores[pick], self.b.scores[pick]
        return self.a.labels[pick], np.where(swap, a, b), np.where(swap, b, a)

    def evidence(self, labels, scores):
        return Evidence("simulated", "simulated", np.arange(len(labels)), labels, scores)

    def worse(self, rng, broken, group=None, condition=None, repaired=0.0):
        """The new model fails on a share `broken` of the leaves and repairs a share of all other errors."""
        labels, served, new = self.pair(rng)
        new = np.where(rng.random(len(new))[:, None] < repaired, 1.0, new)
        hit = rng.random(len(new)) < broken
        if group is not None:
            hit &= labels == group
        columns = slice(None) if condition is None else [condition]
        new[np.ix_(hit, np.arange(len(CONDITIONS))[columns])] = 0
        return self.evidence(labels, new), self.evidence(labels, served)


def released(world, seed, **defect):
    """Share of runs in which each rule releases the new model."""
    rng = np.random.default_rng(seed)
    ours = plain = 0
    for _ in range(RUNS):
        new, served = world.worse(rng, **defect)
        ours += decide(new, served, world.rules, SECOND).release
        plain += new.scores.mean() > served.scores.mean()
    return ours / RUNS, plain / RUNS


def wrong_pass(world, seed, name, loss):
    """How often the check `name` passes for a model whose true loss is exactly the forbidden one."""
    kind, _, target = name.partition(", ")
    where = {"condition": CONDITIONS.index(target)} if kind == "accuracy" else {"group": CLASSES.index(target)}
    level = np.mean(dict(views(world.average))[name])
    rng, passed = np.random.default_rng(seed), 0
    for _ in range(RUNS):
        new, served = world.worse(rng, broken=loss / level, **where)
        difference = dict(views(new))[name] - dict(views(served))[name]
        passed += e_value(difference, loss) >= evidence_needed(world.rules, SECOND)
    return passed / RUNS


class Source:
    """An endless source of leaves whose embeddings are distributed like those of PlantVillage.

    Each class has its own mean. Leaves scatter around it, and the four photographs of a leaf around the
    leaf, both normally and with the covariance found in the data, in the plane of the main components.
    """

    def __init__(self, components=32):
        manifest = load_manifest()
        leaf, first = np.unique(manifest.leaf_id, return_index=True)
        labels = manifest.label.map(CLASSES.index).to_numpy()
        with np.load(EMBEDDINGS) as arrays:
            x = arrays["color"] - arrays["color"].mean(axis=0)
        axes = np.linalg.svd(x, full_matrices=False)[2][:components]
        # processors may turn an axis around, which would give other random data sets
        axes *= np.sign(axes[np.arange(components), np.abs(axes).argmax(axis=1)])[:, None]
        x = x @ axes.T
        index = np.searchsorted(leaf, manifest.leaf_id)
        leaves = np.stack([np.bincount(index, x[:, j]) for j in range(components)], axis=1)
        leaves /= np.bincount(index)[:, None]
        self.labels = labels[first]
        self.means = np.stack([leaves[self.labels == c].mean(axis=0) for c in range(len(CLASSES))])
        self.between = np.linalg.cholesky(np.cov(leaves - self.means[self.labels], rowvar=False))
        self.within = np.linalg.cholesky(np.cov(x - leaves[index], rowvar=False) * 4 / 3)

    def draw(self, rng):
        """Four photographs of as many new leaves of each class as the data set has."""
        size = (len(self.labels), self.means.shape[1])
        leaves = self.means[self.labels] + rng.normal(size=size) @ self.between.T
        return leaves[:, None] + rng.normal(size=(size[0], 4, size[1])) @ self.within.T


def cross_validated(source, seed, folds, repeats, alpha, kept):
    """Score of every leaf of one drawn data set, for a recipe with all components and one with a few."""
    rng = np.random.default_rng(seed)
    x, labels = source.draw(rng), source.labels
    scores = np.zeros((2, len(labels)))
    for _ in range(repeats):
        fold = np.empty(len(labels), dtype=int)
        for c in range(len(CLASSES)):
            members = rng.permutation(np.flatnonzero(labels == c))
            fold[members] = np.arange(len(members)) % folds
        for k in range(folds):
            train, test = fold != k, fold == k
            for i, columns in enumerate((slice(None), slice(kept))):
                head = fit_linear(
                    x[train][..., columns].reshape(train.sum() * 4, -1), np.repeat(labels[train], 4), alpha
                )
                answers = head.probabilities(x[test][..., columns].reshape(test.sum() * 4, -1)).argmax(axis=1)
                scores[i, test] += (answers.reshape(-1, 4) == labels[test][:, None]).mean(axis=1) / repeats
    return scores


def error_under_cross_validation(params, runs, parallel):
    """How often a check at level alpha passes, when the new recipe loses exactly the forbidden amount.

    The true loss of the weaker recipe is its mean loss over all drawn data sets. It is used as the limit, so
    that every pass is an error.
    """
    from scipy.stats import binomtest

    source, setting, level = Source(), params["evaluate"], params["release"]["alpha"]
    alpha = params["classifiers"]["linear"]["alpha"]
    result = {"data_sets": runs, "level": level}
    for number, (name, kept) in enumerate(WEAKER.items()):
        jobs = (
            delayed(cross_validated)(source, 1000 * (number + 1) + i, setting["folds"], setting["repeats"], alpha, kept)
            for i in range(runs)
        )
        served, new = np.stack(parallel(jobs), axis=1)
        part = slice(None) if name == "accuracy" else source.labels == CLASSES.index("healthy")
        difference = (new - served)[:, part]
        loss = -difference.mean()
        errors = sum(e_value(x, loss) >= 1 / level for x in difference)
        spread = difference.mean(axis=1).std() * np.sqrt(difference.shape[1]) / difference.std(axis=1).mean()
        result[name] = {
            "loss": round(float(loss), 4),
            "errors": errors / runs,
            "errors_at_most": round(float(binomtest(errors, runs).proportion_ci(0.9).high), 4),
            "spread": round(float(spread), 3),
        }
    return result


def main():
    rules = load_params()["release"]
    models = {name: Evidence.load(EVIDENCE / f"{name}.npz") for name in recipes(load_params())}
    results = {"first": {}, "decisions": []}
    for name, evidence in models.items():
        outcome = decide(evidence, None, rules)
        results["first"][name] = {"release": outcome.release, "failed": outcome.failed}
    for new, served in permutations(models, 2):
        outcome = decide(models[new], models[served], rules, SECOND)
        results["decisions"].append(
            {
                "new": new,
                "served": served,
                "gain": round(float(models[new].scores.mean() - models[served].scores.mean()), 4),
                "release": outcome.release,
                "failed": outcome.failed,
            }
        )

    a, b = models["released"], models["stronger_penalty"]
    world = World(a, b, rules)
    healthy = CLASSES.index("healthy")
    level = float(world.average.scores[a.labels == healthy].mean())
    errors = 1 - float(world.average.scores.mean())
    losses, gains = np.arange(0, 0.401, 0.025), np.arange(0, 1.01, 0.1)
    names = list(rules["loss"])
    parallel = Parallel(n_jobs=-1)
    harm = parallel(
        delayed(released)(world, i, broken=x / level, group=healthy, repaired=0.8) for i, x in enumerate(losses)
    )
    gain = parallel(delayed(released)(world, 100 + i, broken=0.0, repaired=x) for i, x in enumerate(gains))
    passes = parallel(delayed(wrong_pass)(world, 200 + i, n, rules["loss"][n]) for i, n in enumerate(names))
    results["simulation"] = {
        "runs": RUNS,
        "loss_of_healthy_recall": losses.round(4).tolist(),
        "released_despite_loss": [x[0] for x in harm],
        "released_despite_loss_plain": [x[1] for x in harm],
        "gain_of_mean_accuracy": (gains * errors).round(4).tolist(),
        "released_after_gain": [x[0] for x in gain],
        "released_after_gain_plain": [x[1] for x in gain],
        "wrong_passes_at_the_limit": dict(zip(names, passes, strict=True)),
    }
    results["cross_validation"] = error_under_cross_validation(load_params(), DATA_SETS, parallel)
    (RESULTS / "release.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
