"""Fit the released model on all leaves and write the bundle."""

import json
import shutil

import numpy as np

from . import CLASSES
from .config import BACKBONE, BUNDLE, EMBEDDINGS, ROOT, load_params
from .data import load_manifest
from .head import fit_head, stack
from .novelty import fit_novelty
from .predict import FILES, checksum


def main():
    params = load_params()
    train, novelty = params["train"], params["novelty"]
    manifest = load_manifest()
    labels, leaves = manifest.label.map(CLASSES.index).to_numpy(), manifest.leaf_id.to_numpy()
    with np.load(EMBEDDINGS) as arrays:
        data = {v: arrays[v] for v in {*train["versions"], "color"}}

    everything = np.arange(len(labels))
    head = fit_head(*stack(data, train["versions"], everything, labels), train["alpha"])
    familiar = fit_novelty(data["color"], labels, leaves, novelty["neighbours"], train["seed"])

    shutil.rmtree(BUNDLE, ignore_errors=True)
    BUNDLE.mkdir(parents=True)
    shutil.copy(BACKBONE, BUNDLE / "backbone.onnx")
    head.save(BUNDLE / "head.npz")
    familiar.save(BUNDLE / "novelty.npz")
    sums = {name: checksum(BUNDLE / name) for name in FILES}
    info = {
        "version": checksum(BUNDLE / "head.npz")[:12],
        "classes": CLASSES,
        "false_alarm": novelty["false_alarm"],
        "alpha": train["alpha"],
        "photographs": len(labels),
        "leaves": int(manifest.leaf_id.nunique()),
        "training_versions": train["versions"],
        "data": {k: params["data"][k] for k in ("source", "commit")},
        "backbone": params["backbone"]["name"],
        "licence": "CC BY-SA 3.0, as the training photographs",
        "manifest_sha256": checksum(ROOT / "data/manifest.csv"),
        "sha256": sums,
    }
    (BUNDLE / "bundle.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote model {info['version']}")


if __name__ == "__main__":
    main()
