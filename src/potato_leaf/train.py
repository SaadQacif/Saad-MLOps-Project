"""Fit the model on all leaves and write the bundle."""

import json
import shutil
from pathlib import Path

import numpy as np

from . import CLASSES
from .backbone import Embedder
from .config import BACKBONE, BUNDLE, EMBEDDINGS, MANIFEST, fingerprint, load_params, source
from .data import load_manifest
from .head import fit_head, stack
from .images import preprocess
from .novelty import fit_novelty
from .predict import FILES, checksum, drawn_leaf


def recipe(params, versions=None, alpha=None):
    """Identifies everything that decides the trained model, apart from the photographs."""
    train = params["train"]
    train = train | {"versions": versions or train["versions"], "alpha": alpha or train["alpha"]}
    return fingerprint([train, params["novelty"], params["backbone"], source("images"), source("head")])


def build(folder=BUNDLE, versions=None, alpha=None):
    """Fit one recipe on all leaves and write its bundle. Without arguments it is the recipe in params.yaml."""
    params = load_params()
    train, novelty = params["train"], params["novelty"]
    versions, alpha = versions or train["versions"], alpha or train["alpha"]
    manifest = load_manifest()
    labels, leaves = manifest.label.map(CLASSES.index).to_numpy(), manifest.leaf_id.to_numpy()
    with np.load(EMBEDDINGS) as arrays:
        data = {v: arrays[v] for v in {*versions, "color"}}

    everything = np.arange(len(labels))
    head = fit_head(*stack(data, versions, everything, labels), alpha)
    familiar = fit_novelty(data["color"], labels, leaves, novelty["neighbours"], train["seed"])

    folder = Path(folder)
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    shutil.copy(BACKBONE, folder / "backbone.onnx")
    head.save(folder / "head.npz")
    familiar.save(folder / "novelty.npz")
    sums = {name: checksum(folder / name) for name in FILES}
    answer = head.probabilities(Embedder(BACKBONE)(preprocess(drawn_leaf())[None]))[0]
    info = {
        "version": fingerprint([CLASSES, novelty["false_alarm"], sums]),
        "recipe": recipe(params, versions, alpha),
        "classes": CLASSES,
        "false_alarm": novelty["false_alarm"],
        "alpha": alpha,
        "photographs": len(labels),
        "leaves": int(manifest.leaf_id.nunique()),
        "training_versions": versions,
        "data": {k: params["data"][k] for k in ("source", "commit")},
        "backbone": params["backbone"]["name"],
        "licence": "CC BY-SA 3.0, as the training photographs",
        "manifest_sha256": checksum(MANIFEST),
        "test_card": answer.tolist(),
        "sha256": sums,
    }
    (folder / "bundle.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info


if __name__ == "__main__":
    print(f"Wrote model {build()['version']}")
