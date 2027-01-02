"""How close the photographs of different partitions are to each other: python -m potato_leaf.shift.neighbours.

The manifest separates the partitions by acquisition group, and a group ends when the camera rests for ten seconds.
This is an inference from the capture times. No published record says which plant a photograph shows. This step
measures what the inference leaves open. It searches for similar photographs in different partitions, also below the
similarity at which the manifest counts two files as one photograph, and among the photographs of the source domain.
It records when each group was photographed, so that `summarise` can repeat the analyses with longer pauses between
groups, which join more of the photographs of one plant. No classifier and no position is used.
"""

import json

import numpy as np
import pandas as pd

from ..config import ROOT
from ..data import load_manifest, photo_path
from .audit import TURNS, candidates, describe_all, standardised
from .collect import FOLDER, targets

TIMES = ROOT / "research/data/times.csv"
OUTPUT = ROOT / "research/results/neighbours.json"
BITS = 14  # of 63 in which the fingerprints may differ; the manifest allows 10
LIKENESS = (0.95, 0.9, 0.85, 0.8)  # the manifest counts photographs above the first value as one
PAUSES = (10, 30, 60, 120, 300, 600)  # seconds


def likenesses(described, limit=BITS):
    """The largest correlation of the grey images for each pair with similar fingerprints, in any orientation."""
    upright, found = [standardised(d["thumbnail"]) for d in described], {}
    for i, j, turn in candidates(described, limit):
        other = standardised(TURNS[turn](described[j]["thumbnail"])) if turn else upright[j]
        pair = (min(i, j), max(i, j))
        found[pair] = max(found.get(pair, -1.0), float(upright[i] @ other))
    return found


def crossing(found, parts, labels):
    """Pairs in different parts above each likeness, and how many of them have different classes."""
    table = {}
    for limit in LIKENESS:
        pairs = [(i, j) for (i, j), value in found.items() if value >= limit and parts[i] != parts[j]]
        kinds = pd.Series([" / ".join(sorted((parts[i], parts[j]))) for i, j in pairs], dtype=str)
        table[str(limit)] = {
            "pairs": len(pairs),
            "with different classes": sum(labels[i] != labels[j] for i, j in pairs),
            "by partitions": {str(k): int(v) for k, v in kinds.value_counts().sort_index().items()},
        }
    return table


def times(table, taken):
    """One row for every group with a known time: its first and last photograph in the manifest."""
    moment = pd.to_datetime(pd.Series(taken, index=table.index), format="%Y:%m:%d %H:%M:%S", errors="coerce")
    known = table.assign(moment=moment).dropna(subset="moment")
    keys = ["collection", "partition", "label", "group"]
    found = known.groupby(keys).moment.agg(start="min", end="max").reset_index()
    return found.sort_values(["collection", "start", "group"], ignore_index=True)


def chains(start, end, pause):
    """Numbers of the chains of groups in which nobody rested for more than `pause` seconds."""
    start, end = (np.asarray(v, dtype="datetime64[s]").astype(np.int64) for v in (start, end))
    order = np.argsort(start, kind="stable")
    before = np.maximum.accumulate(end[order])
    number = np.empty(len(start), dtype=int)
    number[order] = np.cumsum(np.append(0, start[order][1:] - before[:-1] > pause))
    return number


def nearest(groups):
    """For every pause, the share of the test groups with a group of the same class in another partition so close by."""
    close = {str(p): [] for p in PAUSES}
    for _, rows in groups.groupby("label"):
        start, end = (rows[k].to_numpy("datetime64[s]").astype(np.int64) for k in ("start", "end"))
        test = (rows.partition == "test").to_numpy()
        gap = np.maximum(start[test][:, None] - end[~test], start[~test] - end[test][:, None]).min(axis=1)
        for p in PAUSES:
            close[str(p)].append(gap <= p)
    return {k: round(float(np.concatenate(v).mean()), 4) for k, v in close.items()}


def main():
    table, source = targets(), load_manifest()
    paths = [FOLDER / f"{name}.jpg" for name in table.sha256] + [photo_path(r, "color") for r in source.itertuples()]
    described = describe_all(paths)
    parts = [*table.partition, *["source"] * len(source)]
    found = likenesses(described)
    groups = times(table, [d["taken"] for d in described[: len(table)]])
    evaluated = groups[(groups.collection == "tanzania-2023") & (groups.partition != "adaptation")]
    result = {
        "photographs": len(table),
        "source photographs": len(source),
        "similar pairs in different partitions": crossing(found, parts, [*table.label, *source.label]),
        "groups with a known time": groups.groupby("collection").size().to_dict(),
        "groups": table.groupby("collection").group.nunique().to_dict(),
        "test groups with a neighbour in another partition": nearest(evaluated),
    }
    groups.to_csv(TIMES, index=False, lineterminator="\n")
    OUTPUT.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
