"""Compare freshly measured results with the ones committed in the repository.

Used by CI after `dvc repro --force`. Small differences between processors are allowed.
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


committed = subprocess.run(
    ["git", "show", "HEAD:results/evaluation.json"], check=True, capture_output=True, text=True
).stdout
old = dict(numbers(json.loads(committed)))
new = dict(numbers(json.loads((RESULTS / "evaluation.json").read_text(encoding="utf-8"))))
assert old.keys() == new.keys(), "The two files hold different measurements."


def allowed(name):
    if "/confusion/" in name or "/predicted/" in name:
        return 3  # photographs
    return 0.03 if "/alarms/" in name else 0.01


off = {name: (value, new[name]) for name, value in old.items() if abs(value - new[name]) > allowed(name)}
for name, (before, after) in off.items():
    print(f"{name}: {before} in the repository, {after} now")
if off:
    raise SystemExit(f"{len(off)} of {len(old)} results differ")
print(f"All {len(old)} results agree")
