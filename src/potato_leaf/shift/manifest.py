"""Build the manifest of the field photographs from the two public collections: python -m potato_leaf.shift.manifest.

The step downloads both collections, removes copies and photographs with conflicting classes, groups the photographs
that depend on each other, and assigns the groups to the partitions of docs/research/protocol.md. No classifier is
used. The result is research/data/targets.csv, which the other steps read, so this step runs only to verify it.
"""

import argparse
import json
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .. import CLASSES
from ..config import ROOT, load_params
from .audit import components, describe_all, described_or_none, near_pairs
from .collect import READERS, TARGETS, api, archive, download, extract_all, photographs

WORK = ROOT / "research/collections"
COUNTS = ROOT / "research/results/collections.json"
SEED = 2026
PER_GROUP = 5  # photographs of one group that a partition may hold
SHARES = {"selection": 0.15, "calibration": 0.30, "test": 0.55}
ADAPTATION = 300  # photographs of each class
FIRST = {"earlyblt": "early_blight", "lateblt": "late_blight", "healthy": "healthy"}
# Both blights are evaluated on the same three days, in equal numbers of groups per day.
BLIGHT_DAYS = ("2023-01-27", "2023-02-02", "2023-02-23")
HEALTHY_FROM = "2023-01-17"  # healthy leaves were not photographed on those days
ADAPTATION_DAYS = {
    "early_blight": ("2023-02-15",),
    "late_blight": ("2023-02-14", "2023-02-20", "2023-02-21"),
    "healthy": tuple(f"2023-01-{day:02d}" for day in range(7, 17)),
}


def bursts(taken, gap):
    """Numbers of the bursts in which photographs follow each other within `gap` seconds."""
    time = pd.to_datetime(pd.Series(np.asarray(taken)), format="%Y:%m:%d %H:%M:%S", errors="coerce")
    order = np.argsort(time.to_numpy(), kind="stable")
    late = time.iloc[order].diff().dt.total_seconds().to_numpy() > gap
    number = np.empty(len(time), dtype=int)
    number[order] = np.cumsum(late)
    return number


def organize(table, pairs, gap, block=1):
    """Keep one photograph of all that are near-duplicates, and number the groups of dependent photographs.

    Near-duplicates with several classes are left out. A group holds the photographs of one class that were taken in
    one burst. Photographs without a capture time are grouped in blocks of `block` neighbours in the order of the rows.
    """
    copies = pd.Series(components(len(table), pairs))
    labels = table.label.reset_index(drop=True)
    table = table.assign(burst=bursts(table.taken, gap)).reset_index(drop=True)
    table = table[~copies.duplicated() & (labels.groupby(copies).transform("nunique") == 1)]
    untimed = table.taken == ""
    blocks = table[untimed].groupby("label").cumcount() // block
    keys = "taken " + table.burst.astype(str)
    keys[untimed] = "block " + blocks.astype(str)
    groups = pd.factorize(table.label + " " + keys)[0]
    return table.assign(group=groups, day=day_of(table.taken)).drop(columns="burst").reset_index(drop=True)


def in_rounds(table, rng, rounds=PER_GROUP):
    """The photographs in random order: one of each group, then a second one of each group, and so on."""
    mixed = table.iloc[rng.permutation(len(table))]
    turn = mixed.groupby("group").cumcount()
    return mixed[turn < rounds].assign(turn=turn).sort_values("turn", kind="stable").drop(columns="turn")


def equal(table, rng):
    """The same number of photographs of every class. The later photographs of a group are dropped first."""
    parts = [in_rounds(part, rng) for _, part in table.groupby("label")]
    fewest = min(map(len, parts))
    return pd.concat([part.iloc[:fewest] for part in parts])


def split_first(table, rng):
    """Partitions of the first collection. A group and a day of a blight lie on one side of adaptation."""
    parts = []
    for label, days in ADAPTATION_DAYS.items():
        rows = table[(table.label == label) & table.day.isin(days)]
        parts.append(in_rounds(rows, rng).iloc[:ADAPTATION].assign(partition="adaptation"))
    chosen = {label: [] for label in CLASSES}
    for day in BLIGHT_DAYS:
        found = {c: table[(table.label == c) & (table.day == day)].group.unique() for c in CLASSES[:2]}
        size = min(map(len, found.values()))
        for label, groups in found.items():
            chosen[label].append(rng.permutation(groups)[:size])
    size = sum(map(len, chosen[CLASSES[0]]))
    healthy = table[(table.label == "healthy") & (table.day >= HEALTHY_FROM) & (table.day < "2023-02")]
    chosen["healthy"].append(rng.permutation(healthy.group.unique())[:size])
    names = {}
    for days in chosen.values():
        for groups in days:  # already in random order
            limits = np.round(np.cumsum([0, *SHARES.values()]) * len(groups)).astype(int)
            for name, start, end in zip(SHARES, limits[:-1], limits[1:], strict=True):
                names |= dict.fromkeys(groups[start:end], name)
    rest = table[table.group.isin(names)]
    rest = rest.assign(partition=rest.group.map(names))
    parts += [equal(part, rng) for _, part in rest.groupby("partition")]
    return pd.concat(parts)


def split_second(table, rng):
    return equal(table, rng).assign(partition="replication")


def assign(first, second):
    """The manifest from the two tables of distinct photographs."""
    rng = np.random.default_rng(SEED)
    parts = {"tanzania-2023": split_first(first, rng), "tanzania-2025": split_second(second, rng)}
    table = pd.concat([p.assign(collection=c, group=[f"{c[-2:]}-{g}" for g in p.group]) for c, p in parts.items()])
    columns = ["collection", "partition", "label", "group", "day", "archive", "file", "sha256"]
    return table[columns].sort_values(columns[:3] + ["file"], ignore_index=True)


def distinct(described, labels, **more):
    """One row per content, without the contents that lie in several classes."""
    names = ("sha256", "taken", "camera", "width", "height", "brightness", "contrast", "sharpness")
    table = pd.DataFrame({k: [d[k] for d in described] for k in names} | {"label": labels} | more)
    table["position"] = np.arange(len(table))
    table = table[table.groupby("sha256").label.transform("nunique") == 1]
    return table.drop_duplicates("sha256").reset_index(drop=True)


def counts(described, labels, table, pairs, organized, unreadable=0):
    """What the audit reports about one collection, for `table` with the distinct contents and its `organized` part."""
    contents = pd.DataFrame({"sha256": [d["sha256"] for d in described], "label": list(labels)})
    files, classes = contents.label.value_counts(), contents.groupby("sha256").label.nunique()
    different = [(i, j) for i, j in pairs if table.label.iloc[i] != table.label.iloc[j]]
    return {
        "unreadable": unreadable,
        "readable": files.to_dict(),
        "identical_to_another_file": (
            files - contents.drop_duplicates(["sha256", "label"]).label.value_counts()
        ).to_dict(),
        "contents_with_several_classes": int((classes > 1).sum()),
        "distinct_contents": table.label.value_counts().to_dict(),
        "near_duplicate_pairs": len(pairs),
        "near_duplicate_pairs_with_different_classes": len(different),
        "photographs": organized.label.value_counts().to_dict(),
        "groups": organized.groupby("label").group.nunique().to_dict(),
        "days": {c: part.day.value_counts().sort_index().to_dict() for c, part in organized.groupby("label")},
        "cameras": organized.camera.value_counts().to_dict(),
        "quantiles_5_50_95": {
            c: {k: np.quantile(part[k], [0.05, 0.5, 0.95]).round(1).tolist() for k in ("brightness", "sharpness")}
            for c, part in organized.groupby("label")
        },
    }


def day_of(taken):
    return taken.str.slice(0, 10).str.replace(":", "-")


def first_table(record, gap):
    """All photographs of the collection of 2023, whose files name the class."""
    folder = WORK / "tanzania-2023"
    described, labels, archives, files, unreadable = [], [], [], [], 0
    for file in api(record):
        path = download(file, folder)
        where = extract_all(path, folder / path.stem)
        path.unlink()
        names = sorted(where.rglob("*.jpg"))
        found = describe_all(names)
        good = [i for i, d in enumerate(found) if d is not None]
        unreadable += len(names) - len(good)
        print(file["key"], len(names), "files", flush=True)
        described += [found[i] for i in good]
        files += [names[i].name for i in good]
        archives += [file["key"]] * len(good)
        labels += [FIRST[path.stem]] * len(good)
        shutil.rmtree(where)
    table = distinct(described, labels, archive=archives, file=files)
    kept = [described[i] for i in table.position]
    pairs = near_pairs(kept)
    organized = organize(table, pairs, gap)
    return organized, kept, counts(described, labels, table, pairs, organized, unreadable)


def second_table(record, setting):
    """Every fifth photograph of the collection of 2025, in the order of the numbers in the file names."""
    folder, rows = WORK / "tanzania-2025", []
    for file in api(record):
        label = {"EARLYBLT": "early_blight", "LATEBLT": "late_blight", "HEALTHY": "healthy"}[file["key"].split("_")[0]]
        with archive(file) as content:
            entries = [(int(re.findall(r"\d+", Path(e.filename).stem)[-1]), e) for e in photographs(content)]
        rows += [(label, number, file["key"], e.filename, e.CRC) for number, e in entries]
    table = pd.DataFrame(rows, columns=["label", "number", "archive", "file", "crc"])
    all_files = {"files": table.label.value_counts().to_dict(), "contents_by_crc": int(table.crc.nunique())}
    table = table.sort_values(["label", "number", "archive"]).drop_duplicates("crc")
    order = table.groupby("label").cumcount()
    table = table[order % setting["every"] == setting["start"]].reset_index(drop=True)
    described, files = [None] * len(table), {f["key"]: f for f in api(record)}
    folder.mkdir(parents=True, exist_ok=True)

    def look(part):
        key, rows = part
        with archive(files[key]) as content:
            for i, name in rows.file.items():
                path = folder / f"{i}.jpg"
                path.write_bytes(content.fetch(name))
                described[i] = described_or_none(path)
                path.unlink()
        print(key, len(rows), "photographs", flush=True)

    with ThreadPoolExecutor(READERS) as pool:
        list(pool.map(look, table.groupby("archive")))
    good = [i for i, d in enumerate(described) if d is not None]
    table, described = table.iloc[good].reset_index(drop=True), [described[i] for i in good]
    labels, more = table.label.to_numpy(), {k: table[k].to_numpy() for k in ("archive", "file", "number")}
    table = distinct(described, labels, **more)
    kept = [described[i] for i in table.position]
    pairs = near_pairs(kept)
    organized = organize(table, pairs, setting["gap"], setting["block"])
    return organized, kept, all_files | counts(described, labels, table, pairs, organized)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--verify", action="store_true", help="compare the result with the repository and write nothing"
    )
    verify = parser.parse_args(argv).verify
    settings = load_params(ROOT / "research/params.yaml")["collections"]
    first, seen, about_first = first_table(settings["tanzania-2023"]["record"], settings["tanzania-2023"]["gap"])
    second, new, about_second = second_table(settings["tanzania-2025"]["record"], settings["tanzania-2025"])
    linked = {new[j - len(seen)]["sha256"] for i, j in near_pairs(seen + new) if i < len(seen) <= j}
    second = second[~second.sha256.isin(linked)]
    table, about = assign(first, second), {"tanzania-2023": about_first, "tanzania-2025": about_second}
    about["photographs of the second collection that also lie in the first"] = len(linked)
    outputs = {
        TARGETS: table.to_csv(index=False, lineterminator="\n"),
        COUNTS: json.dumps(about, indent=1, sort_keys=True) + "\n",
    }
    print(table.groupby(["partition", "label"]).agg(photographs=("file", "size"), groups=("group", "nunique")))
    for path, text in outputs.items():
        if not verify:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        elif path.read_text(encoding="utf-8") != text:
            raise SystemExit(f"The collections give another content than {path.name} in the repository.")
    if verify:
        print("The manifest and the counts are reproduced exactly.")


if __name__ == "__main__":
    main()
