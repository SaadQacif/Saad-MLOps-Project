"""Evaluate the files that would be deployed, and ask the registry for the field: ... shift.deployment.

Every other number of the study comes from stored features. Here the three methods on which the report focuses are
written as bundles, and each bundle answers the original field photographs through the code of the service. The result
is compared with the stored probabilities, and it is the evidence for the external criteria. At the end, a registry that
serves the baseline decides whether this model may be used in the field. It is a registry of its own, so the decision
can be repeated and the one of the repository stays as it is.

The step needs the trained model and its evidence, which `dvc repro` writes, the original photographs and the features
of the networks.
"""

import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

from ..classifiers import Linear, fit
from ..config import BUNDLE, EVIDENCE, fingerprint, load_params
from ..data import load_manifest
from ..novelty import fit_novelty
from ..release import Evidence, Registry
from ..train import write_bundle
from . import gate
from .collect import targets
from .experiment import Data
from .measure import Field, measure
from .models import AUGMENTATIONS, BASELINE, stack
from .represent import HOME, stored
from .summarise import Stored, focus

RESULTS = HOME / "results"
OUTPUT, KEPT = RESULTS / "deployment.json", RESULTS / "evidence"


def widened(model, varies):
    """A linear classifier for all features, from one that was fitted without the constant ones."""
    mean, scale = np.zeros(len(varies)), np.ones(len(varies))
    weights = np.zeros((len(varies), model.weights.shape[1]))
    mean[varies], scale[varies], weights[varies] = model.mean, model.scale, model.weights
    return Linear(mean, scale, weights, model.bias)


def bundle(cell, folder):
    """The model of one cell of the study in the format of the service. Only cells without an alignment are needed."""
    if (cell.alignment, cell.classifier) != ("none", "linear"):
        raise ValueError(f"{cell.name} is not one of the methods that are evaluated as a bundle.")
    params, manifest, path = load_params(), load_manifest(), stored(cell.network)
    with np.load(path) as arrays:
        data = Data(dict(arrays), manifest, targets())
    versions, labels = AUGMENTATIONS[cell.augmentation], data.labels
    x = stack(data.source, versions, np.arange(len(labels)))
    varies = np.ptp(x, axis=0) > 0
    known = np.tile(labels, len(versions)), np.tile(data.leaves, len(versions))
    model = widened(fit("linear", x[:, varies], *known, params["classifiers"]), varies)
    about = {
        "recipe": fingerprint([cell.name, params["classifiers"]["linear"]]),
        "false_alarm": params["novelty"]["false_alarm"],
        "settings": {"linear": params["classifiers"]["linear"]},
        "training_versions": versions,
        "backbone": load_params(HOME / "params.yaml")["networks"][cell.network]["name"],
        "licence": "CC BY-SA 3.0, as the training photographs",
    }
    familiar = fit_novelty(data.source["color"], data.leaves, params["novelty"], 0)
    return write_bundle(folder, path.with_suffix(".onnx"), {"linear": model}, "linear", familiar, about)


def compared(evidence, cell):
    """Differences between the answers of the bundle and the stored probabilities of the study."""
    with np.load(RESULTS / f"parts/{cell.network}.npz") as arrays:
        table, p = targets(), arrays[f"{cell.name}/target"]
    where = {name: i for i, name in enumerate(table.sha256)}
    rows = np.array([where[name] for name in evidence.photographs])
    difference = np.abs(evidence.probabilities - p[rows]).max(axis=1)
    return {
        "photographs": len(rows),
        "largest_difference": float(difference.max()),
        "other_class": int((evidence.probabilities.argmax(axis=1) != p[rows].argmax(axis=1)).sum()),
    }


def main():
    cells, field, found = focus(Stored()), Field(), {"bundles": {}}
    shutil.rmtree(KEPT, ignore_errors=True)
    KEPT.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as folder:
        for title, cell in cells.items():
            path = BUNDLE if cell == BASELINE else Path(folder) / title.replace(" ", "-")
            if cell != BASELINE:
                bundle(cell, path)
            evidence, size = measure(path, field), sum(f.stat().st_size for f in Path(path).iterdir())
            entry = {"cell": cell.name, "evidence": evidence.save(KEPT), "bundle_mb": round(size / 2**20, 1)}
            found["bundles"][title] = entry | {"cost": evidence.cost, "against the study": compared(evidence, cell)}
            print(title, found["bundles"][title], flush=True)
        place = Path(folder) / "registry", Path(folder) / ".env"
        registry = Registry(*place, targets=field.manifest, limits=field.params)
        rules = load_params()["release"]
        laboratory = Evidence.load(EVIDENCE / "released.npz")
        if not registry.propose(BUNDLE, laboratory, rules).release:
            raise SystemExit("The baseline does not pass the rules for the laboratory.")
        decision, event = registry.propose(BUNDLE, laboratory, rules, field.photographs), registry.events()[-1]
    found["registry"] = {k: event[k] for k in ("action", "scope", "model", "failed")}
    found["registry"] |= {"checks": decision.checks, "threshold": event["external"]["threshold"]}
    found["evaluator"] = gate.External.load(KEPT, found["bundles"]["baseline"]["evidence"]).evaluator
    OUTPUT.write_text(json.dumps(found, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
