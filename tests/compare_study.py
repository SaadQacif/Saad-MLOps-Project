"""Compare the results of a complete run of the study with the ones committed in the repository.

The workflow `Research` calls it after the last step, on a machine that started from the public photographs. It compares
every stored probability, every number of every result file and every conclusion. Features can differ between machines
in their last digits, so a number may differ by less than a limit that depends on its kind. Any larger difference, any
other text or decision, and any missing value ends the workflow with an error. Section 15 of docs/research/report.md
gives the reasons for the limits. `python tests/compare_study.py FILE` also writes the largest differences to a file,
with the run, its commit and its processors. The repository keeps this file as research/reproduction.json. Further
arguments name fields that are not compared, which is necessary after a change of the protocol that adds or replaces a
criterion, and the file lists them.
"""

import io
import json
import os
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np

from potato_leaf.config import ROOT
from potato_leaf.shift import tables
from potato_leaf.shift.summarise import RESULTS

# Arrays: the largest difference for a single photograph, and the largest mean difference for one array.
PROBABILITY, MEAN = 0.005, 0.0005
SCORE = 0.001  # relative difference of a distance, of a similarity or of a property of the photograph
RANK = 0.01  # a p-value of the novelty test, which moves in steps of 0.0023 to 0.0046 when two scores change places
OTHER_CLASS = 0.002  # share of the photographs to which one method assigns another class

# Numbers in the result files. Every number that no set below names is compared with the limit of a measure.
MEASURE = 0.001  # log loss, Brier score, calibration error, confidence, areas, thresholds, temperatures
SHARE = 0.006  # accuracies, recalls, coverages, risks and their intervals, which count photographs
COUNT = 0.002  # photographs that were counted because of a prediction, as a share of all photographs of the count
P_VALUE = 0.01
RELATIVE = 0.02  # quantities without a fixed scale, as a share of the committed value

SHARES = {
    *("value", "low", "high", "difference", "accuracy", "balanced_accuracy", "macro_f1", "recall", "precision"),
    *("coverage", "risk", "coverage_by_class", "rejected_by_class", "rejected_by_class_at_half_coverage", "found"),
    *("coverage_at_risk", "curve", "single", "mean_size", "accuracy of the accepted", "identification", "corrected"),
    *("exchange_rate", "error_rate_by_quarter", "reliability", "severity", "novelty", "without each day"),
}
P_VALUES = {"p", "p_holm", "p of the strictest threshold", "homogeneity of the days"}
COUNTS = {"confusion", "answers", "errors", "accepted", "confident_errors", "confident_answers"}
UNSCALED = {"evidence", "effective", "largest_share", "mmd2", "proxy", "degrees", "ratio of the standard errors"}
UNSCALED |= {"evidence at the strictest threshold"}
# What describes the machine, the time of the run or the exact bits of a file, and what ranks nearly equal numbers.
IGNORED = {
    *("machine", "cost", "seconds", "features", "evaluator", "commit", "model", "served", "candidate"),
    *("latency (ms)", "memory (MB)", "against the study", "most_confident_errors"),
}


@dataclass(frozen=True)
class Difference:
    where: str
    kind: str
    size: float
    limit: float
    text: str

    @property
    def excessive(self):
        return not self.size <= self.limit


def committed(name):
    show = ["git", "show", f"HEAD:research/results/{name}"]
    return subprocess.run(show, check=True, capture_output=True, cwd=ROOT).stdout


def arrays(content):
    with np.load(io.BytesIO(content), allow_pickle=False) as file:
        return {k: file[k] for k in file.files}


# Numbers, texts and decisions of the result files ------------------------------------------------


def kind_of(path, old):
    """The kind of a value and its limit. `path` holds the names and positions that lead to it."""
    names = [k for k in path if isinstance(k, str)]
    last = names[-1]
    if isinstance(old, bool | str | None) or (isinstance(old, int) and last not in COUNTS):
        return "text, decision or number of the design", 0.0
    if last in COUNTS:
        return "count of predictions", max(1.0, COUNT * abs(old))
    if last in P_VALUES:
        return "p-value", P_VALUE
    if last in UNSCALED:
        return "quantity without a fixed scale", RELATIVE * abs(old)
    if last in SHARES or SHARES & set(names):
        return "share of photographs", SHARE
    return "measure of the probabilities", MEASURE


def differences(old, new, path):
    """Every value of two result files beside its limit. A value that only one of them has exceeds every limit."""
    where = "/".join(map(str, path))
    if isinstance(old, dict) and isinstance(new, dict):
        if old.get("check") in IGNORED:  # a measured time or memory, whose decision is compared
            old, new = ({k: v for k, v in x.items() if k != "value"} for x in (old, new))
        for key in old.keys() | new.keys():
            if key in IGNORED or (key == "evidence" and isinstance(old.get(key), str)):  # the name is a checksum
                continue
            if key not in old or key not in new:
                yield Difference(f"{where}/{key}", "missing value", np.inf, 0.0, "only in one of the two runs")
            else:
                yield from differences(old[key], new[key], (*path, key))
    elif isinstance(old, list) and isinstance(new, list):
        if len(old) != len(new):
            yield Difference(where, "missing value", np.inf, 0.0, f"{len(old)} values, now {len(new)}")
        for i, (a, b) in enumerate(zip(old, new, strict=False)):
            yield from differences(a, b, (*path, i))
    else:
        kind, limit = kind_of(path, old)
        numbers = all(isinstance(v, int | float) and not isinstance(v, bool) for v in (old, new))
        size = float(abs(old - new)) if numbers else (0.0 if type(old) is type(new) and old == new else np.inf)
        yield Difference(where, kind, size, limit, f"{old} in the repository, {new} now")


# Arrays ------------------------------------------------------------------------------------------


def array_differences(name, old, new):
    """Differences of the arrays of one file, by the kind of the array."""
    if old.keys() != new.keys():
        yield Difference(name, "missing array", np.inf, 0.0, f"{sorted(old.keys() ^ new.keys())}")
    for key in sorted(old.keys() & new.keys()):
        a, b, where = old[key], new[key], f"{name}: {key}"
        if a.shape != b.shape or a.dtype.kind != b.dtype.kind:
            yield Difference(where, "missing array", np.inf, 0.0, f"{a.shape} {a.dtype}, now {b.shape} {b.dtype}")
            continue
        if a.dtype.kind not in "fiu":
            if key != "settings":
                equal = np.array_equal(a, b)
                yield Difference(where, "text array", 0.0 if equal else np.inf, 0.0, "")
            continue
        a, b = a.astype(np.float64), b.astype(np.float64)
        known = np.isfinite(a)  # a method does not evaluate the photographs that it adapted to
        if not np.array_equal(known, np.isfinite(b)):
            yield Difference(where, "missing array", np.inf, 0.0, "holds answers for other photographs")
            continue
        gap = np.abs(a - b)[known]
        novelty = name.startswith("reference") or key.endswith("novelty_p") or key == "familiarity"
        if a.ndim == 2 and a.shape[1] == 3 and "properties" not in key:
            rows = known.all(axis=1)
            moved = float((a[rows].argmax(axis=1) != b[rows].argmax(axis=1)).mean())
            text = f"{100 * moved:.2f}% of the photographs have another class"
            yield Difference(where, "photographs with another class", moved, OTHER_CLASS, text)
            text = f"a probability differs by {gap.max():.4f}"
            yield Difference(where, "probability", float(gap.max()), PROBABILITY, text)
            text = f"the probabilities differ by {gap.mean():.5f} on average"
            yield Difference(where, "mean difference of the probabilities", float(gap.mean()), MEAN, text)
        elif novelty:
            text = f"a p-value differs by {gap.max():.4f}"
            yield Difference(where, "p-value of the novelty test", float(gap.max()), RANK, text)
        elif name.startswith("occlusion"):  # the change of the log-odds by one covered square
            yield Difference(where, "influence of a square", float(gap.max()), SHARE, f"differs by {gap.max():.4f}")
        else:
            share = gap / np.maximum(np.abs(a[known]), 1e-3)
            yield Difference(where, "score", float(share.max(initial=0)), SCORE, f"differs by {share.max():.2%}")


def compare(read_old, read_new, files):
    """Every difference between two sets of results. `read_old` and `read_new` return the bytes of a file."""
    for name in files:
        old, new = read_old(name), read_new(name)
        if name.endswith(".json"):
            yield from differences(json.loads(old), json.loads(new), (name.removesuffix(".json"),))
        else:
            yield from array_differences(name, arrays(old), arrays(new))
    # The evidence of a bundle has a name that depends on every bit, so the two files of one role are compared.
    bundles = [json.loads(read("deployment.json"))["bundles"] for read in (read_old, read_new)]
    for role in bundles[0].keys() & bundles[1].keys():
        old, new = (
            arrays(read(f"evidence/{b[role]['evidence']}.npz"))
            for read, b in zip((read_old, read_new), bundles, strict=True)
        )
        yield from array_differences(f"evidence of the method {role}", old, new)


def stored_files():
    """The result files of the repository, without the ones whose names depend on their content, and the figures."""
    listed = subprocess.run(
        ["git", "ls-files", "research/results"], check=True, capture_output=True, text=True, cwd=ROOT
    )
    names = [line.removeprefix("research/results/") for line in listed.stdout.splitlines()]
    return [n for n in names if n.endswith((".json", ".npz")) and not n.startswith("evidence/")]


def largest(found):
    """The largest difference of every kind in units of its limit, which the workflow prints."""
    kinds = defaultdict(list)
    for d in found:
        kinds[d.kind].append(d)
    rows = []
    for kind, members in sorted(kinds.items()):
        worst = max(members, key=lambda d: d.size / d.limit if d.limit else d.size)
        rows.append([kind, len(members), float(worst.size), float(worst.limit), worst.where])
    return rows


def origin():
    """The run and the commit that produced the results, and the processors of its machines."""
    networks = json.loads((RESULTS / "networks.json").read_text(encoding="utf-8"))
    bundles = json.loads((RESULTS / "deployment.json").read_text(encoding="utf-8"))["bundles"]
    found = {n: v["features"]["machine"]["processor"] for n, v in networks.items()}
    return {
        "run": os.environ.get("GITHUB_RUN_ID"),
        "commit": os.environ.get("GITHUB_SHA"),
        "date": datetime.now(UTC).date().isoformat(),
        "processors": found | {"bundles": next(iter(bundles.values()))["cost"]["machine"]["processor"]},
    }


def main(record=None, *left_out):
    IGNORED.update(left_out)
    found = list(compare(committed, lambda name: (RESULTS / name).read_bytes(), stored_files()))
    rows = largest(found)
    head = ["Kind", "Comparisons", "Largest difference", "Limit", "Place"]
    print(
        tables.table(head, [[k, f"{n:,}", f"{size:.2g}", f"{limit:.2g}", where] for k, n, size, limit, where in rows])
    )
    problems = [f"{d.where}: {d.kind}, {d.text}" for d in found if d.excessive]
    if record:
        kinds = {k: {"comparisons": n, "largest": size, "limit": limit} for k, n, size, limit, _ in rows}
        with open(record, "w", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    origin() | {"left out": left_out, "excessive": len(problems), "differences": kinds}, indent=1
                )
                + "\n"
            )
    if problems:
        raise SystemExit("\n".join([f"\n{len(problems)} differences exceed their limits:", *problems[:100]]))
    print("\nAll numbers agree with the repository within their limits, and all conclusions are the same.")


if __name__ == "__main__":
    main(*sys.argv[1:])
