"""Writes the web page that runs the released model in a visitor's browser.

    npm ci --prefix web
    python -m potato_leaf.page [folder]
    python -m http.server --directory site

The page needs no server of its own, because the network, the classifier, the familiarity check and the
monitor run on the visitor's machine through web/model.js. The folder holds the model that the registry
serves, some example photographs and the files of web/. GitHub publishes it after every check has passed.
"""

import argparse
import json
import os
import shutil
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from PIL import Image

from .classifiers import Classifier
from .config import RESULTS, ROOT, load_params
from .data import load_manifest, photo_path
from .images import swap_background
from .novelty import Novelty
from .predict import BundleError, checksum, read_bundle
from .recipes import recipes
from .release import Refused, Registry

WEB = ROOT / "web"
STUDY = ROOT / "research/results"
MODEL = ("backbone.onnx", "arrays.bin")
PAGE = ("index.html", "style.css", "app.js", "model.js")
RUNTIME = {
    "ort.wasm.min.mjs": "onnxruntime-web/dist/ort.wasm.min.mjs",
    "ort-wasm-simd-threaded.mjs": "onnxruntime-web/dist/ort-wasm-simd-threaded.mjs",
    "ort-wasm-simd-threaded.wasm": "onnxruntime-web/dist/ort-wasm-simd-threaded.wasm",
    "inter.woff2": "@fontsource-variable/inter/files/inter-latin-wght-normal.woff2",
    "inter-license.txt": "@fontsource-variable/inter/LICENSE",
}


def write_arrays(bundle, info, path):
    """All arrays of the classifiers and the familiarity check in one file, and where each of them starts.

    Every number takes eight bytes, or four where it was stored with four.
    """
    parts = {info["classifier"]: "classifier.npz"} | info["others"]
    parts = {kind: Classifier.load(bundle / file).arrays() for kind, file in parts.items()}
    parts["novelty"] = asdict(Novelty.load(bundle / "novelty.npz"))
    index, start = {}, 0
    with open(path, "wb") as f:
        for part, arrays in parts.items():
            index[part] = {}
            for name, values in arrays.items():
                kind = values.dtype.newbyteorder("<") if values.dtype.name in ("float32", "int32") else "<f8"
                start += f.write(bytes(-start % 8))
                index[part][name] = {"type": np.dtype(kind).name, "start": start, "shape": values.shape}
                start += f.write(values.astype(kind).tobytes())
    return index


def write_examples(folder, count=4, seed=0):
    """Random photographs of each class, half of them as they are and half with another background."""
    folder.mkdir()
    rng, examples = np.random.default_rng(seed), []
    rows = load_manifest().groupby("label").sample(2 * count, random_state=seed)
    for i, row in enumerate(rows.itertuples()):
        kind = "laboratory" if i % 2 == 0 else "background"
        source, target = photo_path(row, "color"), folder / f"{i:02d}.jpg"
        if kind == "laboratory":
            shutil.copyfile(source, target)
        else:
            with Image.open(source) as color, Image.open(photo_path(row, "segmented")) as leaf:
                swap_background(color, leaf, rng).save(target, quality=95)
        examples.append({"file": f"{folder.name}/{target.name}", "label": row.label, "kind": kind})
    return examples


def results(info):
    """The measured quality of each classifier, which the page states beside every answer."""
    evaluation = json.loads((RESULTS / "evaluation.json").read_text(encoding="utf-8"))
    known, quality = recipes(load_params()), {}
    for kind in (info["classifier"], *info["others"]):
        name = known["released" if kind == info["classifier"] else kind].name
        quality[kind] = {
            "new_leaves": evaluation["models"][name]["color"]["accuracy"],
            "new_background": evaluation["models"][name]["swapped_test"]["accuracy"],
            "web": evaluation["field"][name]["accuracy"],
        }
    flagged = evaluation["monitor"]["flagged"]
    study = {n: json.loads((STUDY / f"{n}.json").read_text(encoding="utf-8")) for n in ("focus", "matrix", "novelty")}
    served = study["matrix"][study["focus"]["baseline"]]
    sizes = {n: served[n]["photographs"] for n in ("test", "replication")}
    rejected = sum(study["novelty"]["mobilenet"][n]["0.01"] * size for n, size in sizes.items())
    return {
        "photographs": evaluation["photographs"],
        "leaves": evaluation["leaves"],
        "classifiers": quality,
        "flagged_web": flagged["field"],
        "flagged_new_leaves": flagged["color"],
        "farms": {"2023": served["test"]["interval"], "2025": served["replication"]["interval"]},
        "flagged_farms": rejected / sum(sizes.values()),
    }


def write_page(folder, registry):
    """Write the page for the model that the registry serves and return what the page says about it."""
    state = registry.state()
    if not state.served:
        raise Refused("No model has been released.")
    bundle = registry.bundle(state.served)
    info = read_bundle(bundle)
    released = [e for e in registry.events() if (e["action"], e["model"]) == ("release", state.served)][-1]
    folder = Path(folder)
    shutil.rmtree(folder, ignore_errors=True)
    (folder / "runtime").mkdir(parents=True)
    for name in PAGE:
        shutil.copyfile(WEB / name, folder / name)
    for name, source in RUNTIME.items():
        shutil.copyfile(WEB / "node_modules" / source, folder / "runtime" / name)
    shutil.copyfile(bundle / "backbone.onnx", folder / "backbone.onnx")
    arrays = write_arrays(bundle, info, folder / "arrays.bin")
    page = {
        **{k: info[k] for k in ("version", "classes", "false_alarm", "test_card", "licence")},
        "classifier": info["classifier"],
        "others": list(info["others"]),
        "mean_run": load_params()["monitor"]["mean_run"],
        "arrays": arrays,
        "files": {name: checksum(folder / name) for name in MODEL},
        "size": sum((folder / name).stat().st_size for name in MODEL),
        "examples": write_examples(folder / "examples"),
        "results": results(info),
        "released": released["time"],
        "built": datetime.now(UTC).isoformat(timespec="seconds"),
        "commit": os.environ.get("GITHUB_SHA", ""),
        "run": os.environ.get("GITHUB_RUN_ID", ""),
    }
    (folder / "model.json").write_text(json.dumps(page, indent=2) + "\n", encoding="utf-8")
    return page


def main(argv=None):
    parser = argparse.ArgumentParser(description="Write the page that runs the released model in a browser.")
    parser.add_argument("folder", nargs="?", type=Path, default=ROOT / "site")
    args = parser.parse_args(argv)
    try:
        page = write_page(args.folder, Registry())
    except (Refused, BundleError, OSError) as error:
        print(f"no page written: {error}")
        return 2
    size = sum(p.stat().st_size for p in args.folder.rglob("*") if p.is_file()) / 2**20
    print(f"{args.folder} holds the page of model {page['version']} ({size:.0f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
