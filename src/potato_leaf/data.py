"""Download the photographs at fixed commits and check them against data/manifest.csv.

The manifest has one row per photograph: its class, the leaf it shows and the checksums of its two
versions. PlantVillage photographed each potato leaf four times, so every split in this project is
made on `leaf_id`.
"""

import argparse
import csv
import hashlib
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from . import CLASSES, FOLDERS
from .config import FIELD, MANIFEST, PLANTVILLAGE, load_params

FIELD_FOLDERS = {"early_blight": "Potato leaf early blight", "late_blight": "Potato leaf late blight"}


def sparse_checkout(url, commit, patterns, target):
    """Fetch only the files that match `patterns` from one commit of a git repository."""

    def git(*args):
        subprocess.run(["git", "-C", str(target), *args], check=True, capture_output=True)

    shutil.rmtree(target, ignore_errors=True)
    target.mkdir(parents=True)
    git("init", "-q")
    git("remote", "add", "origin", url)
    git("config", "core.sparseCheckout", "true")
    git("config", "core.sparseCheckoutCone", "false")
    (target / ".git/info").mkdir(exist_ok=True)
    (target / ".git/info/sparse-checkout").write_text("\n".join(patterns) + "\n")
    git("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", commit)
    git("checkout", "-q", "FETCH_HEAD")


def fetch(params):
    """Download both datasets into data/raw, without their git folders."""
    work = PLANTVILLAGE.parent / "checkout"
    patterns = [f"/raw/{v}/{f}/" for v in ("color", "segmented") for f in FOLDERS.values()]
    patterns += [f"/leaf_grouping/filtered_leafmaps/{f}.csv" for f in FOLDERS.values()]
    sparse_checkout(params["source"], params["commit"], patterns, work)
    shutil.rmtree(PLANTVILLAGE, ignore_errors=True)
    shutil.move(work / "raw", PLANTVILLAGE)
    shutil.move(work / "leaf_grouping/filtered_leafmaps", PLANTVILLAGE / "leaves")
    sparse_checkout(
        params["field_source"], params["field_commit"], ["/train/Potato leaf*/", "/test/Potato leaf*/"], work
    )
    shutil.rmtree(FIELD, ignore_errors=True)
    for label, folder in FIELD_FOLDERS.items():
        (FIELD / label).mkdir(parents=True)
        for path in sorted(work.glob(f"*/{folder}/*")):
            shutil.move(path, FIELD / label / path.name)
    shutil.rmtree(work)


def build_manifest(root=PLANTVILLAGE):
    """Describe every photograph under `root`, which holds color/, segmented/ and leaves/."""
    rows = []
    for label, folder in FOLDERS.items():
        with open(root / "leaves" / f"{folder}.csv", newline="") as f:
            leaf = {Path(r["File Name"]).stem.lower(): int(float(r["Leaf #"])) for r in csv.DictReader(f)}
        for path in sorted((root / "color" / folder).iterdir()):
            photo = path.stem.split("___", 1)[1]
            segmented = root / "segmented" / folder / f"{path.stem}_final_masked.jpg"
            rows.append(
                {
                    "photo": path.stem,
                    "label": label,
                    "leaf_id": f"{label}_{leaf[photo.lower()]:03d}",
                    "sha256_color": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "sha256_segmented": hashlib.sha256(segmented.read_bytes()).hexdigest(),
                }
            )
    return pd.DataFrame(rows)


def load_manifest():
    return pd.read_csv(MANIFEST)


def photo_path(row, version, root=PLANTVILLAGE):
    name = f"{row.photo}.JPG" if version == "color" else f"{row.photo}_final_masked.jpg"
    return root / version / FOLDERS[row.label] / name


def field_photos(root=FIELD):
    """Paths and classes of the PlantDoc potato photographs, which are never used for training."""
    paths = [p for label in FIELD_FOLDERS for p in sorted((root / label).iterdir())]
    return paths, np.array([CLASSES.index(p.parent.name) for p in paths])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-manifest", action="store_true", help="replace data/manifest.csv")
    args = parser.parse_args()
    fetch(load_params()["data"])
    found = build_manifest()
    if args.write_manifest:
        found.to_csv(MANIFEST, index=False)
    if not found.equals(load_manifest()):
        raise SystemExit("The downloaded photographs differ from data/manifest.csv.")
    print(f"{len(found)} photographs of {found.leaf_id.nunique()} leaves match the manifest")
    print(f"{len(field_photos()[0])} field photographs downloaded")


if __name__ == "__main__":
    main()
