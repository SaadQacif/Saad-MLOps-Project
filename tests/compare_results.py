"""Compare freshly measured results with the ones committed in the repository.

Used by CI after `dvc repro --force`. Small differences between processors are allowed. The calibration error depends on
every probability, so its narrow limit finds a change that leaves the predicted classes alone.
"""

import json
import subprocess

from potato_leaf.config import RESULTS


def numbers(tree, path=""):
    if isinstance(tree, dict):
        for key, value in tree.items():
            yield from numbers(value, f"{path}/{key}")
    elif isinstance(tree, list):
        for i, value in enumerate(tree):
            yield from numbers(value, f"{path}/{i}")
    elif isinstance(tree, int | float):
        yield path, float(tree)


def committed(name):
    show = ["git", "show", f"HEAD:results/{name}.json"]
    return json.loads(subprocess.run(show, check=True, capture_output=True, text=True).stdout)


def allowed(name, value):
    if name.endswith("/calibration_error"):
        return 0.001
    if "/confusion/" in name or "/predicted/" in name:
        return 3  # photographs
    if name.endswith(("/median", "/p90")):
        return max(1, 0.1 * value)  # photographs until an alarm
    if "/false_alarms_" in name:
        return max(0.1, 0.25 * value)
    if name.endswith("/evidence_of_a_gain"):
        return 0.2 * value
    if name.endswith("/spread"):
        return 0.1  # a standard deviation from 500 data sets is known to 3%
    if "/simulation/" in name or "/cross_validation/" in name:
        return 0.03  # shares of random runs
    return max(0.01, 0.02 * value) if "/shift/" in name else 0.01


def main():
    old, new = {}, {}
    for name in ("evaluation", "features", "release"):
        old.update(numbers(committed(name), name))
        new.update(numbers(json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8")), name))
    assert old.keys() == new.keys(), f"Measured in only one of the two: {sorted(old.keys() ^ new.keys())}"

    off = {name: (value, new[name]) for name, value in old.items() if abs(value - new[name]) > allowed(name, value)}
    for name, (before, after) in off.items():
        print(f"{name}: {before} in the repository, {after} now")
    if off:
        raise SystemExit(f"{len(off)} of {len(old)} results differ")
    print(f"All {len(old)} results agree")


if __name__ == "__main__":
    main()
