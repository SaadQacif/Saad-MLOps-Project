"""Compare the results of a complete run of the study with the ones committed in the repository.

The workflow `Research` calls it after the last step, on a machine that started from the public photographs. The
features depend on the processor in their last digits, so a few photographs may change their class. Any larger
difference, and any other conclusion, ends the workflow with an error.
"""

import io
import json
import subprocess

import numpy as np

from potato_leaf.config import ROOT
from potato_leaf.shift import tables
from potato_leaf.shift.models import NETWORKS
from potato_leaf.shift.summarise import RESULTS

OTHER_CLASS = 0.01  # largest accepted share of photographs with another predicted class, for any classifier


def committed(name):
    show = ["git", "show", f"HEAD:research/results/{name}"]
    return subprocess.run(show, check=True, capture_output=True, cwd=ROOT).stdout


def arrays(content):
    with np.load(io.BytesIO(content)) as file:
        return {k: file[k] for k in file.files}


def conclusions(read):
    """Every decision on which the text of the report depends."""
    tested = read("hypotheses.json")
    return {
        "compared methods": read("focus.json"),
        "hypotheses": {
            f"{collection}, {name}": ("higher" if h["difference"] > 0 else "lower") if h["p_holm"] < 0.05 else "open"
            for collection, every in tested.items()
            for name, h in every.items()
        },
        "external criteria": {c["check"]: c["passed"] for c in read("promotion.json")["checks"]},
        "registry": read("deployment.json")["registry"]["action"],
    }


def main():
    rows, problems = [], []
    for network in NETWORKS:
        name = f"parts/{network}.npz"
        old, new = arrays(committed(name)), arrays((RESULTS / name).read_bytes())
        if old.keys() != new.keys():
            raise SystemExit(f"{name} contains other arrays: {sorted(old.keys() ^ new.keys())}")
        classifiers = [k for k in old if old[k].ndim == 2 and old[k].shape[1] == 3]
        largest = max(float(np.abs(old[k].astype(float) - new[k]).max()) for k in classifiers)
        moved = {k: float((old[k].argmax(axis=1) != new[k].argmax(axis=1)).mean()) for k in classifiers}
        worst = max(moved, key=moved.get)
        rows.append([network, len(classifiers), f"{largest:.4f}", f"{100 * moved[worst]:.2f}"])
        changed = {k: v for k, v in moved.items() if v > OTHER_CLASS}
        problems += [f"{k}: {100 * v:.2f}% of the photographs have another class" for k, v in changed.items()]
    print(tables.table(["Network", "Arrays of probabilities", "Largest difference", "Other class, at most (%)"], rows))
    old = conclusions(lambda name: json.loads(committed(name)))
    new = conclusions(lambda name: json.loads((RESULTS / name).read_text(encoding="utf-8")))
    problems += [f"Another conclusion, {k}: {old[k]} in the repository, {new[k]} now" for k in old if old[k] != new[k]]
    if problems:
        raise SystemExit("\n".join(problems))
    print("\nAll conclusions agree with the repository.")


if __name__ == "__main__":
    main()
