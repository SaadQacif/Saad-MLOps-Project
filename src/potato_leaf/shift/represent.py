"""Prepare the images of the study and compute the features of one network.

python -m potato_leaf.shift.represent prepare     the centre squares of the field photographs, and their properties
python -m potato_leaf.shift.represent NETWORK     the features of all images, for a name in research/params.yaml
"""

import json
import os
import platform
import resource
import sys
import time

import numpy as np
from PIL import Image

from ..backbone import Embedder
from ..config import ROOT, load_params
from ..data import field_photos, load_manifest, photo_path
from ..images import MEAN, STD, preprocess, vary_camera
from ..versions import versions
from .collect import place, targets
from .networks import export, features
from .perturb import perturbed

HOME = ROOT / "research"
FEATURES = HOME / "features"
SQUARES = HOME / "photographs/squares.npz"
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


def machine():
    """What the measured times and the memory depend on."""
    model = platform.processor()
    if os.path.exists("/proc/cpuinfo"):
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            model = next((line.split(":", 1)[1].strip() for line in f if line.startswith("model name")), model)
    return {"processor": model, "cores": os.cpu_count(), "system": platform.system(), "python": sys.version.split()[0]}


def main(name):
    params = load_params(HOME / "params.yaml")["networks"][name]
    FEATURES.mkdir(parents=True, exist_ok=True)
    path, started = FEATURES / f"{name}.onnx", time.time()
    difference = export(params, path)
    network, manifest = Embedder(path), load_manifest()
    begun = time.time()
    found = features(network, enumerate(manifest.itertuples()), source_versions)
    arrays = {f"source/{k}": v for k, v in found.items()}
    rows = first_photographs(manifest)
    found = features(network, zip(rows.index, rows.itertuples(), strict=True), changed, batch=16)
    arrays |= {f"changed/{k}": v for k, v in found.items()}
    with np.load(SQUARES) as stored:
        squares, measured = stored["squares"], stored["properties"]
    arrays["target"] = features(network, squares, network_input)
    arrays["plantdoc"] = features(network, field_photos()[0], opened)
    images, seconds = sum(map(len, arrays.values())), time.time() - begun

    single, example, times = Embedder(path, threads=1), network_input(squares[0])[None], []
    for _ in range(40):
        begin = time.perf_counter()
        single(example)
        times.append(1000 * (time.perf_counter() - begin))
    record = {
        "outputs": int(arrays["target"].shape[1]),
        "images": int(images),
        "seconds": round(seconds),
        "seconds_for_the_export": round(begun - started),
        "difference_from_torch": difference,
        "file_mb": round(path.stat().st_size / 2**20, 1),
        "latency_ms_one_thread": round(float(np.median(times)), 1),
        "peak_memory_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
        "machine": machine(),
    }
    np.savez(FEATURES / f"{name}.npz", **{k: v.astype(np.float32) for k, v in arrays.items()}, properties=measured)
    (FEATURES / f"{name}.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(record))


if __name__ == "__main__":
    prepare() if sys.argv[1] == "prepare" else main(sys.argv[1])
