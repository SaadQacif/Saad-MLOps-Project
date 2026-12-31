"""Duplicates, label conflicts and image quality of a collection of photographs. No classifier is used."""

import hashlib
import json
import re
import urllib.parse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from .. import CLASSES
from ..config import ROOT
from ..data import field_photos, load_manifest, photo_path

PLANTDOC = ROOT / "research/data/plantdoc.csv"  # `confirmed` marks single photographs whose name states their class

SIDE = 32
COSINES = np.cos(np.pi * (2 * np.arange(SIDE) + 1) * np.arange(SIDE)[:, None] / (2 * SIDE))
CANDIDATE = 10  # bits of 63 in which the fingerprints of candidates may differ
SAME = 0.95  # correlation of the grey images above which candidates count as copies of one photograph

LATE = r"late ?blight|phyto?phth?ora|phytophora|infestans"
EARLY = r"early ?blight|alternaria|solani"
OTHER = r"tomato|septoria|botrytis|pepper|virus|mosaic|scab"


def fingerprint(image):
    """Perceptual hash: the signs of the 63 lowest cosine frequencies of the grey image, relative to their median."""
    grey = np.asarray(image.convert("L").resize((SIDE, SIDE), Image.Resampling.BILINEAR), dtype=np.float64)
    low = (COSINES @ grey @ COSINES.T)[:8, :8].ravel()[1:]
    return np.packbits(np.append(low > np.median(low), False))


def describe(path):
    """Checksum, fingerprints of the photograph and its reflection and rotations, and simple measures of quality."""
    with Image.open(path) as opened:
        width, height = opened.size
        notes = opened.getexif()
        taken = notes.get_ifd(0x8769).get(36867) or notes.get(306) or ""
        opened.draft("RGB", (512, 512))
        small = ImageOps.exif_transpose(opened).convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
    grey = np.asarray(small.convert("L"), dtype=np.float64)
    edges = 4 * grey[1:-1, 1:-1] - grey[:-2, 1:-1] - grey[2:, 1:-1] - grey[1:-1, :-2] - grey[1:-1, 2:]
    turned = [ImageOps.mirror(small), *(small.rotate(angle) for angle in (90, 180, 270))]
    return {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "taken": str(taken),
        "camera": str(notes.get(272, "")),
        "width": width,
        "height": height,
        "brightness": grey.mean(),
        "contrast": grey.std(),
        "sharpness": edges.var(),
        "thumbnail": np.asarray(small.convert("L").resize((64, 64), Image.Resampling.BOX)),
        "hash": fingerprint(small),
        "turned": np.stack([fingerprint(t) for t in turned]),
    }


def described_or_none(path):
    try:
        return describe(path)
    except (OSError, SyntaxError):  # what Pillow raises for a file that is cut short or no image
        return None


def describe_all(paths, workers=None):
    """Descriptions in the order of the paths, with None for a file that cannot be read."""
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(described_or_none, paths, chunksize=16))


TURNS = (lambda a: a, np.fliplr, np.rot90, lambda a: np.rot90(a, 2), lambda a: np.rot90(a, 3))


def candidates(described, limit=CANDIDATE, block=256):
    """Pairs whose fingerprints differ in at most `limit` bits, with the turn that brings the second to the first."""
    upright = np.stack([d["hash"] for d in described]).view(np.uint64).ravel()
    turned = np.stack([d["turned"] for d in described]).view(np.uint64)[..., 0].T
    for start in range(0, len(upright), block):
        for turn, other in enumerate((upright, *turned)):
            rows, columns = np.nonzero(np.bitwise_count(upright[start : start + block, None] ^ other) <= limit)
            rows += start
            keep = rows < columns if turn == 0 else rows != columns
            for i, j in zip(rows[keep].tolist(), columns[keep].tolist(), strict=True):
                yield i, j, turn


def standardised(image):
    values = image.astype(np.float64).ravel()
    values -= values.mean()
    return values / max(np.linalg.norm(values), 1e-9)


def near_pairs(described, same=SAME, limit=CANDIDATE):
    """Pairs (i, j) with i < j that show one photograph, also when it was resized, turned by a right angle or mirrored.

    Fingerprints alone confuse different leaves that lie in the same way on a plain sheet. A pair therefore also needs
    a correlation of at least `same` between the two grey images of 64 by 64 pixels.
    """
    upright = [standardised(d["thumbnail"]) for d in described]
    pairs = set()
    for i, j, turn in candidates(described, limit):
        if turn:
            likeness = upright[i] @ standardised(TURNS[turn](described[j]["thumbnail"]))
        else:
            likeness = upright[i] @ upright[j]
        if likeness >= same:
            pairs.add((min(i, j), max(i, j)))
    return sorted(pairs)


def components(count, pairs):
    """Group numbers in which linked photographs share a number."""
    parent = list(range(count))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in pairs:
        parent[max(root(i), root(j))] = min(root(i), root(j))
    return np.array([root(i) for i in range(count)])


def disease_in_name(name):
    """The disease that a file name states: early_blight, late_blight, both or none, and any other subject."""
    text = urllib.parse.unquote(urllib.parse.unquote(name)).lower()
    text = re.sub(r"[^a-z]+", " ", text)
    early, late = re.search(EARLY, text), re.search(LATE, text)
    disease = "both" if early and late else "early_blight" if early else "late_blight" if late else "none"
    return disease, sorted(set(re.findall(OTHER, text)))


def summary(described, labels):
    """The counts that the audit reports for one collection."""
    labels = np.asarray(labels)
    pairs = near_pairs(described)
    groups = components(len(described), pairs)
    crossing = [(i, j) for i, j in pairs if labels[i] != labels[j]]
    checksums = [d["sha256"] for d in described]
    quality = {}
    for key in ("width", "height", "brightness", "contrast", "sharpness"):
        values = np.array([d[key] for d in described], dtype=float)
        quality[key] = {
            str(c): [round(float(q), 1) for q in np.quantile(values[labels == c], [0.05, 0.5, 0.95])]
            for c in np.unique(labels)
        }
    return {
        "photographs": len(described),
        "classes": {str(c): int(n) for c, n in zip(*np.unique(labels, return_counts=True), strict=True)},
        "identical_files": len(checksums) - len(set(checksums)),
        "near_duplicate_pairs": len(pairs),
        "photographs_with_a_near_duplicate": len({i for pair in pairs for i in pair}),
        "groups": len(set(groups.tolist())),
        "near_duplicate_pairs_with_different_labels": len(crossing),
        "photographs_with_conflicting_labels": len({i for pair in crossing for i in pair}),
        "quality_quantiles_5_50_95": quality,
    }, groups


def names_against_classes(names, labels):
    """How the diseases in the file names agree with the classes of the photographs."""
    stated = [disease_in_name(n) for n in names]
    return {
        "disease": {
            str(c): dict(Counter(d for (d, _), label in zip(stated, labels, strict=True) if label == c))
            for c in np.unique(labels)
        },
        "other subject": {
            str(c): sum(bool(o) for (_, o), label in zip(stated, labels, strict=True) if label == c)
            for c in np.unique(labels)
        },
    }


def main():
    """The audit of the two data sets of the baseline. `potato_leaf.shift.manifest` audits the field collections."""
    manifest = load_manifest()
    described = describe_all([photo_path(row, "color") for row in manifest.itertuples()])
    plantvillage, groups = summary(described, manifest.label)
    leaves = manifest.leaf_id.to_numpy()
    plantvillage["groups_with_several_leaves"] = sum(len(set(leaves[groups == g])) > 1 for g in np.unique(groups))
    paths, labels = field_photos()
    names = np.array(CLASSES)[labels]
    described = describe_all(paths)
    plantdoc, groups = summary(described, names)
    rows = pd.DataFrame({"file": [p.name for p in paths], "label": names, "group": groups})
    stated = [disease_in_name(n) for n in rows.file]
    agree = np.array([d == c and not o for (d, o), c in zip(stated, names, strict=True)])
    single = (rows.groupby("group").label.transform("nunique") == 1) & ~rows.duplicated("group")
    rows = rows.assign(sha256=[d["sha256"] for d in described], confirmed=agree & single)
    PLANTDOC.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(PLANTDOC, index=False, lineterminator="\n")
    plantdoc["file_names"] = names_against_classes([p.name for p in paths], names)
    target = ROOT / "research/results/audit.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({"plantvillage": plantvillage, "plantdoc": plantdoc}, indent=1) + "\n", "utf-8")


if __name__ == "__main__":
    main()
