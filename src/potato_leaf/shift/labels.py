"""Uncertainty of the published labels, and a kit for an independent adjudication.

python -m potato_leaf.shift.labels draw FOLDER    photographs under neutral names, a form for each expert, and a key
python -m potato_leaf.shift.labels score FOLDER   agreement between the experts and with the published labels

docs/research/labels.md describes the procedure. The experts receive the photographs and the form, never the key.
"""

import csv
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .. import CLASSES
from .collect import FOLDER, targets
from .metrics import interval

SEED, GROUPS = 20270101, 40  # groups of each class from each collection
ANSWERS = (*CLASSES, "other", "cannot tell")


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


def chosen(table, groups=GROUPS, seed=SEED):
    """One photograph of `groups` random groups of every class in both evaluated collections, in random order."""
    rng = np.random.default_rng(seed)
    table = table[table.partition.isin(["test", "replication"])]
    table = table.iloc[rng.permutation(len(table))].drop_duplicates("group")
    drawn = table.groupby(["collection", "label"]).head(groups)
    return drawn.iloc[rng.permutation(len(drawn))].reset_index(drop=True)


def write_table(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)


def draw(folder, photographs=FOLDER):
    """Write the material. The pixels are stored again at full size without the time, the place and the camera."""
    folder, table = Path(folder), chosen(targets())
    (folder / "photographs").mkdir(parents=True)
    names = [f"{i:03d}" for i in range(1, len(table) + 1)]
    for name, row in zip(names, table.itertuples(), strict=True):
        with Image.open(Path(photographs) / f"{row.sha256}.jpg") as image:
            upright = ImageOps.exif_transpose(image).convert("RGB")
        clean = Image.fromarray(np.asarray(upright))  # carries no metadata
        clean.save(folder / "photographs" / f"{name}.jpg", quality=95, subsampling=0)
    write_table(folder / "form.csv", [("photograph", "class", "remark"), *((n, "", "") for n in names)])
    key = table.assign(photograph=names)[["photograph", "sha256", "collection", "label", "group"]]
    write_table(folder / "key.csv", [key.columns, *key.itertuples(index=False)])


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


def score(folder):
    """Compare the returned files form-NAME.csv with each other, and their majority with the published labels."""
    folder = Path(folder)
    with open(folder / "key.csv", encoding="utf-8", newline="") as f:
        key = sorted(csv.DictReader(f), key=lambda row: row["photograph"])
    names, published, place, groups = (
        np.array([row[k] for row in key]) for k in ("photograph", "label", "collection", "group")
    )
    forms = {p.stem.removeprefix("form-"): read_form(p, names) for p in sorted(folder.glob("form-*.csv"))}
    if not forms:
        raise SystemExit("No file form-NAME.csv was found.")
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


if __name__ == "__main__":
    command, folder = sys.argv[1:]
    print(json.dumps({"draw": draw, "score": score}[command](folder), indent=1))
