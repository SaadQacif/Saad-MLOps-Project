"""Prepare the images of the study and compute the features of one network.

python -m potato_leaf.shift.represent prepare     the centre squares of the field photographs, and their properties
python -m potato_leaf.shift.represent NETWORK     the features of all images, for a name in research/params.yaml
"""

import json
import os
import platform
import resource
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
from PIL import Image

from ..backbone import Embedder
from ..config import MANIFEST, ROOT, fingerprint, load_params, source
from ..data import field_photos, load_manifest, photo_path
from ..images import MEAN, STD, preprocess, vary_camera
from ..predict import checksum
from ..versions import versions
from .collect import TARGETS, place, targets
from .networks import export, features
from .perturb import perturbed

HOME = ROOT / "research"
FEATURES = HOME / "features"
SQUARES = HOME / "photographs/squares.npz"
CODE = ("represent.py", "networks.py", "perturb.py")
PROPERTIES = ("brightness", "contrast", "sharpness", "green")


def pixels(array):
    """The 8-bit image behind a network input. `network_input` gives back exactly the same input."""
    return np.rint((array.transpose(1, 2, 0) * STD + MEAN) * 255).astype(np.uint8)


def network_input(square):
    return ((square.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)


def properties(square):
    """Mean and standard deviation of the grey values, variance of their Laplacian, and share of green pixels."""
    grey = np.asarray(Image.fromarray(square).convert("L"), dtype=np.float64)
    edges = 4 * grey[1:-1, 1:-1] - grey[:-2, 1:-1] - grey[2:, 1:-1] - grey[1:-1, :-2] - grey[1:-1, 2:]
    red, green, blue = square.astype(int).transpose(2, 0, 1)
    return grey.mean(), grey.std(), edges.var(), np.mean(2 * green - red - blue > 20)


def opened(path):
    with Image.open(path) as image:
        return preprocess(image)


def prepare():
    squares = np.stack([pixels(opened(place(row))) for row in targets().itertuples()])
    np.savez(SQUARES, squares=squares, properties=np.array([properties(s) for s in squares]))
    print(len(squares), "field photographs prepared")


def source_versions(pair):
    """The versions of the baseline, and one with photometric changes on the original background."""
    index, row = pair
    images = versions(row, index)
    images["photometric"] = vary_camera(images["color"], np.random.default_rng([4, index]))
    return {name: preprocess(image) for name, image in images.items()}


def changed(pair):
    index, row = pair
    with Image.open(photo_path(row, "color")) as color, Image.open(photo_path(row, "segmented")) as segmented:
        images = perturbed(color.convert("RGB"), segmented.convert("RGB"), index)
    return {name: preprocess(image) for name, image in images.items()}


def first_photographs(manifest):
    """One photograph of each leaf, the first in the manifest. The controlled changes are applied to these."""
    return manifest.drop_duplicates("leaf_id")


def severity(row):
    """Share of the leaf that is not green in the segmented photograph, as a measure of the visible damage."""
    with Image.open(photo_path(row, "segmented")) as image:
        colors = np.asarray(image.convert("RGB")).reshape(-1, 3).astype(int)
    leaf = colors[colors.max(axis=1) > 12]
    return np.mean(leaf[:, 1] <= leaf[:, 0])


def identifier(name):
    """Names the features by everything they depend on: weights, images, manifests and the code that prepares them."""
    code = [source("images"), source("versions"), *(Path(__file__).with_name(f).read_text("utf-8") for f in CODE)]
    data = [checksum(MANIFEST), checksum(TARGETS), load_params()["data"]]
    return fingerprint([load_params(HOME / "params.yaml")["networks"][name], data, code])


def stored(name):
    return FEATURES / name / f"{name}-{identifier(name)}.npz"


PACKAGES = ("numpy", "onnxruntime", "pillow", "scikit-learn", "scipy", "timm", "torch")


def commit():
    """The commit of the code, with a mark if files were changed after it."""
    done = subprocess.run(["git", "describe", "--always", "--dirty", "--abbrev=40"], capture_output=True, text=True)
    return done.stdout.strip() or "unknown"


def machine():
    """What the numbers, the measured times and the memory depend on."""
    model = platform.processor()
    if os.path.exists("/proc/cpuinfo"):
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            model = next((line.split(":", 1)[1].strip() for line in f if line.startswith("model name")), model)
    return {
        "processor": model,
        "cores": os.cpu_count(),
        "system": platform.system(),
        "python": platform.python_version(),
        "packages": {p: version(p) for p in PACKAGES},
        "commit": commit(),
    }


def main(name):
    params = load_params(HOME / "params.yaml")["networks"][name]
    target = stored(name)
    if target.exists():
        print(f"{target.name} is up to date")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    path, started = target.with_suffix(".onnx"), time.time()
    difference = export(params, path)
    network, manifest = Embedder(path), load_manifest()
    begun = time.time()
    found = features(network, enumerate(manifest.itertuples()), source_versions)
    arrays = {f"source/{k}": v for k, v in found.items()}
    rows = first_photographs(manifest)
    found = features(network, zip(rows.index, rows.itertuples(), strict=True), changed, batch=16)
    arrays |= {f"changed/{k}": v for k, v in found.items()}
    with np.load(SQUARES) as prepared:
        squares, measured = prepared["squares"], prepared["properties"]
    more = {"properties": measured, "severity": np.array([severity(row) for row in rows.itertuples()])}
    arrays["target"] = features(network, squares, network_input)
    arrays["plantdoc"] = features(network, field_photos()[0], opened)
    images, seconds = sum(map(len, arrays.values())), time.time() - begun

    measuring = [sys.executable, "-m", "potato_leaf.shift.cost", str(path)]
    cost = json.loads(subprocess.run(measuring, check=True, capture_output=True, text=True).stdout)
    record = {
        "features": target.stem,
        "outputs": int(arrays["target"].shape[1]),
        "images": int(images),
        "seconds": round(seconds),
        "seconds_for_the_export": round(begun - started),
        "difference_from_torch": difference,
        "file_mb": round(path.stat().st_size / 2**20, 1),
        "peak_memory_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
        "machine": machine(),
        "one image on one thread": cost,
    }
    np.savez(target, **{k: v.astype(np.float32) for k, v in arrays.items()}, **more)
    target.with_suffix(".json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(record))


if __name__ == "__main__":
    prepare() if sys.argv[1] == "prepare" else main(sys.argv[1])
