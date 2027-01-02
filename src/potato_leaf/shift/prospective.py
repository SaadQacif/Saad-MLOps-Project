"""Sample size and data checks for a validation on new photographs: docs/research/prospective.md.

python -m potato_leaf.shift.prospective size                          numbers of farm visits, by simulation
python -m potato_leaf.shift.prospective check MANIFEST PHOTOGRAPHS [--examined FOLDER ...]
                                                                      problems of a new manifest, before any evaluation

The unit is one visit to one farm on one day. The photographs of a visit share the weather, the soil, the device and
the person, so a visit enters the tests of `gate` with the sum over its photographs. No result of a model is used here.
"""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .. import CLASSES
from ..bets import BETS
from ..config import ROOT, load_params
from ..predict import checksum
from .audit import describe_all, near_pairs
from .days import days_needed
from .gate import PARTITIONS

OUTPUT = ROOT / "research/results/prospective.json"
COLUMNS = ("sha256", "collection", "unit", "group", "label", "partition", "day", "device")
PLANTS = 30  # per visit, one photograph each, ten of every class
RUNS = 4000
VISITS = (20, 30, 40, 50, 60, 80, 100, 120, 150, 200, 250, 300)
# Assumptions of the plan, and no results: risk of the answers, its standard deviation between visits, and coverage
CASES = {"low risk": (0.02, 0.03, 0.8), "moderate risk": (0.04, 0.05, 0.7), "high risk": (0.06, 0.06, 0.7)}


def sums(visits, plants, risk, spread, coverage, rng, runs=RUNS):
    """Answers and wrong answers on every visit, in `runs` repetitions. The risk of a visit has a beta distribution."""
    total = risk * (1 - risk) / spread**2 - 1
    rate = rng.beta(risk * total, (1 - risk) * total, (runs, visits))
    answers = rng.binomial(plants, coverage, (runs, visits))
    return answers, rng.binomial(answers, rate)


def evidence(gains, loss):
    """`bets.evidence_of_gain` for every row."""
    money = np.stack([np.log1p(bet / loss * gains).sum(axis=1) for bet in BETS])
    return np.exp(np.minimum(money, 700)).mean(axis=0)


def power(visits, case, rules, needed, seed=0):
    """Probability that the criteria for the risk, for the risk of one class and for the coverage are satisfied."""
    rng, (risk, spread, coverage) = np.random.default_rng(seed), case
    answers, wrong = sums(visits, PLANTS, risk, spread, coverage, rng)
    each, lost = sums(visits, PLANTS // len(CLASSES), risk, spread, coverage, rng)
    limit, least, most = rules["risk"], rules["coverage"], rules["class_risk"]
    return {
        "risk": float((evidence((limit * answers - wrong) / PLANTS, 1 - limit) >= needed).mean()),
        "risk of one class": float(
            (evidence((most * each - lost) / (PLANTS // len(CLASSES)), 1 - most) >= needed).mean()
        ),
        "coverage": float((evidence(answers / PLANTS - least, least) >= needed).mean()),
    }


def size(rules):
    """For the first candidate: the power on a grid of visits, and the first number that reaches 80% for each case."""
    needed, found = 2 / rules["alpha"], {}
    for name, case in CASES.items():
        grid = {v: power(v, case, rules, needed) for v in VISITS}
        enough = [v for v, p in grid.items() if min(p.values()) >= 0.8]
        # the search for the threshold starts at the one that keeps half of the photographs, with the e-value 1 / alpha
        strictest = {v: power(v, (*case[:2], 0.5), rules, needed / 2)["risk"] for v in VISITS}
        found[name] = {
            "risk": case[0],
            "standard deviation between visits": case[1],
            "coverage": case[2],
            "power": {str(v): p for v, p in grid.items()},
            "visits for a power of 80%": enough[0] if enough else None,
            "calibration visits for a power of 80%": next((v for v, p in strictest.items() if p >= 0.8), None),
        }
    return {
        "plants per visit": PLANTS,
        "runs": RUNS,
        "evidence needed": needed,
        "fewest visits without an error": days_needed(rules["risk"], rules["alpha"] / 2),
        "cases": found,
    }


def structure(rows, rules):
    """Problems that the table itself shows."""
    if not rows or not set(COLUMNS) <= set(rows[0]):
        return [f"The manifest needs the columns {', '.join(COLUMNS)}."]
    found = [f"Row {i} has no value for {k}." for i, r in enumerate(rows, 2) for k in COLUMNS if not r[k]]
    for name, count in Counter(r["sha256"] for r in rows).items():
        if count > 1:
            found.append(f"Photograph {name[:12]} is listed {count} times.")
    for small, large in (("group", "unit"), ("unit", "partition"), ("unit", "day"), ("unit", "collection")):
        places = defaultdict(set)
        for r in rows:
            places[r[small]].add(r[large])
        found += [f"The {small} {k} lies in several values of {large}." for k, v in places.items() if len(v) > 1]
    for name, label in {(r["group"], r["label"]) for r in rows if r["label"] not in CLASSES}:
        found.append(f"The plant {name} has the unknown class {label}.")
    for partition in PARTITIONS:
        part = [r for r in rows if r["partition"] == partition]
        for collection in {r["collection"] for r in rows}:
            if missing := set(CLASSES) - {r["label"] for r in part if r["collection"] == collection}:
                found.append(f"The {partition} partition of {collection} lacks {', '.join(sorted(missing))}.")
    fewest = days_needed(rules["risk"], rules["alpha"] / 2)
    for collection in sorted({r["collection"] for r in rows}):
        units = {r["unit"] for r in rows if (r["partition"], r["collection"]) == ("test", collection)}
        if len(units) < fewest:
            found.append(f"The test partition of {collection} has {len(units)} visits and needs {fewest} at least.")
    return found


def copies(rows, folder, examined=()):
    """Files that differ from the manifest, and photographs that occur twice or in earlier collections."""
    paths, found = [Path(folder) / f"{r['sha256']}.jpg" for r in rows], []
    wrong = [p.name for p in paths if not p.exists() or checksum(p) != p.stem]
    if wrong:
        return [f"{len(wrong)} photographs are missing or differ from the manifest, such as {wrong[0]}."]
    earlier = [p for place in examined for p in sorted(Path(place).glob("*.jpg"))]
    described, count = describe_all([*paths, *earlier]), len(rows)
    kept = [i for i, d in enumerate(described) if d is not None]
    found += [f"Photograph {rows[i]['sha256'][:12]} cannot be read." for i in range(count) if described[i] is None]
    for a, b in near_pairs([described[i] for i in kept]):
        i, j = kept[a], kept[b]
        if i < count <= j:
            found.append(
                f"Photograph {rows[i]['sha256'][:12]} shows the same as the examined {earlier[j - count].name}."
            )
        elif j < count and rows[i]["group"] != rows[j]["group"]:
            names = rows[i]["sha256"][:12], rows[j]["sha256"][:12]
            found.append(f"The photographs {names[0]} and {names[1]} of different plants show the same.")
    for row, d in zip(rows, described[:count], strict=True):
        taken = d["taken"][:10].replace(":", "-") if d else ""
        if taken and taken != row["day"]:
            found.append(f"Photograph {row['sha256'][:12]} was taken on {taken} and not on {row['day']}.")
    return found


def main(argv=None):
    parser = argparse.ArgumentParser(description="Plan a prospective validation and check its manifest.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("size")
    check = commands.add_parser("check")
    check.add_argument("manifest", type=Path)
    check.add_argument("photographs", type=Path)
    check.add_argument("--examined", type=Path, nargs="*", default=(), help="folders of photographs that are known")
    args = parser.parse_args(argv)
    rules = load_params(ROOT / "research/params.yaml")["promotion"]
    if args.command == "size":
        result = size(rules)
        OUTPUT.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
        print(json.dumps({k: v["visits for a power of 80%"] for k, v in result["cases"].items()}))
        return 0
    with open(args.manifest, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    found = structure(rows, rules) or copies(rows, args.photographs, args.examined)
    print("\n".join(found) or "No problem was found.")
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main())
