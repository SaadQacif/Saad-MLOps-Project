"""Fit the model on all leaves and write the bundle."""

import json
import shutil
from pathlib import Path

import numpy as np

from . import CLASSES
from .backbone import Embedder
from .classifiers import KINDS, fit, stack
from .config import BACKBONE, BUNDLE, EMBEDDINGS, MANIFEST, load_params
from .data import load_manifest
from .images import preprocess
from .novelty import fit_novelty
from .predict import FILES, checksum, drawn_leaf, identity
from .recipes import recipes


def build(folder=BUNDLE, name="released"):
    """Fit one recipe on all leaves and write its bundle, with the other kinds of classifier beside it."""
    params = load_params()
    recipe, train, novelty = recipes(params)[name], params["train"], params["novelty"]
    manifest = load_manifest()
    labels, leaves = manifest.label.map(CLASSES.index).to_numpy(), manifest.leaf_id.to_numpy()
    with np.load(EMBEDDINGS) as arrays:
        data = {v: arrays[v] for v in {*recipe.versions, "color"}}

    rows = stack(data, recipe.versions, np.arange(len(labels)), labels, leaves)
    fitted = {kind: fit(kind, *rows, recipe.settings, train["seed"]) for kind in KINDS}
    familiar = fit_novelty(data["color"], leaves, novelty, train["seed"])

    folder = Path(folder)
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    shutil.copy(BACKBONE, folder / "backbone.onnx")
    fitted[recipe.classifier].save(folder / "classifier.npz")
    others = {kind: f"{kind}.npz" for kind in KINDS if kind != recipe.classifier}
    for kind, file in others.items():
        fitted[kind].save(folder / file)
    familiar.save(folder / "novelty.npz")
    sums = {file: checksum(folder / file) for file in (*FILES, *others.values())}
    answer = fitted[recipe.classifier].probabilities(Embedder(BACKBONE)(preprocess(drawn_leaf())[None]))[0]
    info = {
        "recipe": recipe.identity,
        "classifier": recipe.classifier,
        "others": others,
        "classes": CLASSES,
        "false_alarm": novelty["false_alarm"],
        "settings": recipe.settings,
        "photographs": len(labels),
        "leaves": int(manifest.leaf_id.nunique()),
        "training_versions": recipe.versions,
        "data": {k: params["data"][k] for k in ("source", "commit")},
        "backbone": params["backbone"]["name"],
        "licence": "CC BY-SA 3.0, as the training photographs",
        "manifest_sha256": checksum(MANIFEST),
        "test_card": answer.tolist(),
        "sha256": sums,
    }
    info = {"version": identity(info), **info}
    (folder / "bundle.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info


if __name__ == "__main__":
    print(f"Wrote model {build()['version']}")
