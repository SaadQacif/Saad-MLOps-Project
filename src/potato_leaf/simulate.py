"""Apply the release rules to real training recipes, and simulate how often they err.

The simulation draws leaves with replacement from the held-out scores of the released recipe and
gives the new model a known loss or gain, so the right decision is known.
"""

import json
from itertools import permutations

import numpy as np
from joblib import Parallel, delayed

from . import CLASSES
from .bets import e_value
from .config import EVIDENCE, RESULTS, load_params
from .release import CONDITIONS, Evidence, decide, views

RECIPES = {
    "released": "Four versions of each photograph",
    "color_only": "Original photographs only",
    "no_camera": "Without the camera changes",
    "stronger_penalty": "Ten times the penalty",
    "descriptors": "Measured descriptors",
}
RUNS = 2000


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
        ours += decide(new, served, world.rules).release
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
        passed += e_value(difference, loss) >= 1 / world.rules["alpha"]
    return passed / RUNS


def main():
    rules = load_params()["release"]
    models = {name: Evidence.load(EVIDENCE / f"{name}.npz") for name in RECIPES}
    results = {"first": {}, "decisions": []}
    for name, evidence in models.items():
        outcome = decide(evidence, None, rules)
        results["first"][name] = {"release": outcome.release, "failed": outcome.failed}
    for new, served in permutations(models, 2):
        outcome = decide(models[new], models[served], rules)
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
    losses, gains = np.r_[0:0.13:0.02, 0.16:0.41:0.04], np.arange(0, 1.01, 0.1)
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
    (RESULTS / "release.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
