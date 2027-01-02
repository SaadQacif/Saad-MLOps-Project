"""Uncertainty of the published labels, and a kit for an independent adjudication.

python -m potato_leaf.shift.labels draw FOLDER    photographs under neutral names, a form for each expert, and a key
                                                 (--seed, from `release sample`, for a release for the field)
python -m potato_leaf.shift.labels score FOLDER   agreement between the experts and with the published labels
python -m potato_leaf.shift.labels approve FOLDER --name NAME    the review that a release for the field requires

docs/research/labels.md describes the procedure. The experts receive the photographs and the form, never the key.
Without `--seed`, the sample is the one of the study, which a constant seed defines.
`--manifest` and `--photographs` name another set of field photographs than the one of the study.
"""

import argparse
import csv
import json
from datetime import date
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .. import CLASSES
from ..predict import checksum
from .collect import FOLDER, TARGETS
from .metrics import interval
from .review import ANSWERS, drawn, read

NUMBER = 40  # photographs of each class from each collection
SEED = 20270101  # of the sample for the two published collections


def exchange_rate(observed, true):
    """Share of wrong labels between two classes that turns an accuracy `true` into `observed`, or None above 1.

    If a share q of the labels is exchanged independently of the image, a classifier with the accuracy a is counted as
    right with probability a (1 - q) + (1 - a) q.
    """
    q = (true - observed) / (2 * true - 1)
    return float(q) if 0 <= q <= 1 else None


def corrected(observed, rate):
    """The accuracy on two classes behind an observed one, if a share `rate` of the labels is exchanged."""
    return float(np.clip((observed - rate) / (1 - 2 * rate), 0, 1))


def write_table(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)


def draw(folder, photographs=FOLDER, manifest=TARGETS, seed=SEED):
    """Write the material. The pixels are stored again at full size without the time, the place and the camera."""
    folder = Path(folder)
    table = drawn([r for r in read(manifest) if r["partition"] in ("test", "replication")], NUMBER, seed)
    (folder / "photographs").mkdir(parents=True)
    names = [f"{i:03d}" for i in range(1, len(table) + 1)]
    for name, row in zip(names, table, strict=True):
        with Image.open(Path(photographs) / f"{row['sha256']}.jpg") as image:
            upright = ImageOps.exif_transpose(image).convert("RGB")
        clean = Image.fromarray(np.asarray(upright))  # carries no metadata
        clean.save(folder / "photographs" / f"{name}.jpg", quality=95, subsampling=0)
    write_table(folder / "form.csv", [("photograph", "class", "remark"), *((n, "", "") for n in names)])
    columns = ("sha256", "collection", "label", "group")
    key = [(name, *(row.get(k, "") for k in columns)) for name, row in zip(names, table, strict=True)]
    write_table(folder / "key.csv", [("photograph", *columns), *key])


def read_form(path, names):
    """The answers of one expert in the order of `names`. Every photograph needs one of the permitted answers."""
    with open(path, encoding="utf-8", newline="") as f:
        given = {row["photograph"]: row["class"].strip().lower() for row in csv.DictReader(f)}
    wrong = {n: given.get(n) for n in names if given.get(n) not in ANSWERS}
    if wrong or set(given) != set(names):
        raise SystemExit(f"{path.name} does not hold exactly one permitted answer for each photograph: {wrong}")
    return [given[n] for n in names]


def kappa(first, second):
    """Cohen's kappa of two lists of answers."""
    first, second = np.asarray(first), np.asarray(second)
    agreed = np.mean(first == second)
    chance = sum(np.mean(first == c) * np.mean(second == c) for c in np.union1d(first, second))
    return 1.0 if chance == 1 else float((agreed - chance) / (1 - chance))


def returned(folder):
    """The rows of the key, and the answers of every expert in the same order."""
    key = sorted(read(folder / "key.csv"), key=lambda row: row["photograph"])
    names = [row["photograph"] for row in key]
    forms = {p.stem.removeprefix("form-"): read_form(p, names) for p in sorted(folder.glob("form-*.csv"))}
    if not forms:
        raise SystemExit("No file form-NAME.csv was found.")
    return key, forms


def approve(folder, name, manifest=TARGETS):
    """Write review.json, with every answer under the checksum of its photograph, for the declaration of candidates."""
    folder = Path(folder)
    key, forms = returned(folder)
    review = {"manifest": checksum(manifest), "approved_by": name, "date": date.today().isoformat()}
    review["experts"] = {
        expert: {row["sha256"]: answer for row, answer in zip(key, answers, strict=True)}
        for expert, answers in forms.items()
    }
    (folder / "review.json").write_text(json.dumps(review, indent=1) + "\n", encoding="utf-8")
    return {"review": str(folder / "review.json"), "experts": list(forms), "photographs": len(key)}


def score(folder):
    """Compare the returned files form-NAME.csv with each other, and their majority with the published labels."""
    folder = Path(folder)
    key, forms = returned(folder)
    names, published, place, groups = (
        np.array([row[k] for row in key]) for k in ("photograph", "label", "collection", "group")
    )
    votes = np.array([np.sum(np.array(list(forms.values())) == c, axis=0) for c in ANSWERS])
    reference = np.array(ANSWERS)[votes.argmax(axis=0)]
    decided = (2 * votes.max(axis=0) > len(forms)) & np.isin(reference, CLASSES)
    found = {
        "experts": list(forms),
        "photographs": len(names),
        "kappa": {f"{a} and {b}": kappa(forms[a], forms[b]) for a, b in combinations(forms, 2)},
    }
    for name in np.unique(place):
        rows = decided & (place == name)
        labels = np.array([CLASSES.index(c) for c in published[rows]])
        found[str(name)] = {
            "decided by a majority": int(rows.sum()),
            "not decided": int((~decided & (place == name)).sum()),
            "agreement with the published labels": interval(reference[rows] == published[rows], labels, groups[rows]),
            "adjudicated class of each published class": {
                a: {b: int(np.sum((published[rows] == a) & (reference[rows] == b))) for b in CLASSES} for a in CLASSES
            },
        }
    (folder / "agreement.json").write_text(json.dumps(found, indent=1) + "\n", encoding="utf-8")
    return found


def main(argv=None):
    parser = argparse.ArgumentParser(description="Verify the published labels with independent experts.")
    parser.add_argument("command", choices=("draw", "score", "approve"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--manifest", type=Path, default=TARGETS)
    parser.add_argument("--photographs", type=Path, default=FOLDER)
    parser.add_argument("--name", help="the person who is responsible for the review")
    parser.add_argument("--seed", default=SEED, help="the seed that `potato_leaf.release sample` printed")
    args = parser.parse_args(argv)
    if args.command == "draw":
        draw(args.folder, args.photographs, args.manifest, args.seed)
    elif args.command == "score":
        print(json.dumps(score(args.folder), indent=1))
    elif not args.name:
        parser.error("approve needs --name")
    else:
        print(json.dumps(approve(args.folder, args.name, args.manifest), indent=1))


if __name__ == "__main__":
    main()
