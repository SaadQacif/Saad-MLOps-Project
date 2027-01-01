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


def accuracy_changes(old, new):
    """Largest change of a balanced accuracy on the two field collections in percentage points, for every network."""
    return {
        network: max(
            100 * abs(old[cell][name]["balanced_accuracy"] - new[cell][name]["balanced_accuracy"])
            for cell in old
            if cell.startswith(network)
            for name in tables.COLLECTIONS
        )
        for network in NETWORKS
    }


def main():
    def old(name):
        return json.loads(committed(name))

    def new(name):
        return json.loads((RESULTS / name).read_text(encoding="utf-8"))

    rows, problems, change = [], [], accuracy_changes(old("matrix.json"), new("matrix.json"))
    for network in NETWORKS:
        name = f"parts/{network}.npz"
        before, now = arrays(committed(name)), arrays((RESULTS / name).read_bytes())
        if before.keys() != now.keys():
            raise SystemExit(f"{name} contains other arrays: {sorted(before.keys() ^ now.keys())}")
        classifiers, largest, moved = [k for k in before if before[k].ndim == 2 and before[k].shape[1] == 3], 0.0, {}
        for k in classifiers:
            answered = np.isfinite(before[k]).all(axis=1)  # a method does not evaluate the photographs it adapted to
            if not np.array_equal(answered, np.isfinite(now[k]).all(axis=1)):
                raise SystemExit(f"{k} holds answers for other photographs")
            p, q = before[k][answered].astype(float), now[k][answered].astype(float)
            largest = max(largest, float(np.abs(p - q).max()))
            moved[k] = float((p.argmax(axis=1) != q.argmax(axis=1)).mean())
        worst = 100 * max(moved.values())
        rows.append([network, len(classifiers), f"{largest:.4f}", f"{worst:.2f}", f"{change[network]:.2f}"])
        changed = {k: v for k, v in moved.items() if v > OTHER_CLASS}
        problems += [f"{k}: {100 * v:.2f}% of the photographs have another class" for k, v in changed.items()]
    head = ["Network", "Arrays of probabilities", "Largest difference", "Other class, at most (%)"]
    print(tables.table([*head, "Change of a balanced accuracy, at most (points)"], rows))
    before, now = conclusions(old), conclusions(new)
    problems += [
        f"Another conclusion, {k}: {v} in the repository, {now[k]} now" for k, v in before.items() if v != now[k]
    ]
    if problems:
        raise SystemExit("\n".join(problems))
    print("\nAll conclusions agree with the repository.")


if __name__ == "__main__":
    main()
