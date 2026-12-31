"""The released model. The API, the web app and the tests all predict through `Predictor`.

A bundle is a folder with the network, the classifier, the novelty model and bundle.json, which
records the class order, how the model was trained, a checksum of each file, and the answer that the
model gave to one drawn test image when it was built.
"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

from .backbone import Embedder
from .config import BUNDLE
from .head import Head
from .images import preprocess
from .novelty import Novelty

FILES = ("backbone.onnx", "head.npz", "novelty.npz")
FORMATS = ("JPEG", "PNG", "WEBP")
MAX_PIXELS = 50_000_000


class BundleError(Exception):
    """The bundle is incomplete, changed, or does not work on this machine."""


class PhotoError(ValueError):
    """The upload is not a photograph that the service accepts."""


def checksum(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_bundle(folder):
    """Read bundle.json and compare every file with its checksum."""
    folder = Path(folder)
    try:
        info = json.loads((folder / "bundle.json").read_text(encoding="utf-8"))
        changed = [name for name in FILES if checksum(folder / name) != info["sha256"][name]]
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise BundleError(f"The bundle in {folder} cannot be read: {error!r}") from error
    if changed:
        raise BundleError(f"{', '.join(changed)} in {folder} does not match the checksum in bundle.json.")
    return info


def open_photo(file):
    """Open an upload as an image. The size is checked before any pixel is decoded.

    A large JPEG is decoded at a reduced size that still exceeds what the network needs, which keeps
    a 50-megapixel photograph from filling the memory.
    """
    try:
        image = Image.open(file, formats=FORMATS)
        if image.width * image.height > MAX_PIXELS:
            raise PhotoError(f"The photograph has more than {MAX_PIXELS // 10**6} megapixels.")
        image.draft("RGB", (1024, 1024))
        image.load()
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as error:
        raise PhotoError("The file is not a readable JPEG, PNG or WebP photograph.") from error
    return image


def drawn_leaf():
    """A drawn leaf with two spots. Every machine draws the same pixels."""
    y, x = np.mgrid[:320, :256]
    pixels = np.empty((320, 256, 3), dtype=np.uint8)
    pixels[...] = 150 + ((x + 2 * y) % 32)[..., None]
    pixels[((x - 128) / 90) ** 2 + ((y - 160) / 130) ** 2 < 1] = (70, 130, 60)
    for cx, cy in ((100, 120), (150, 200)):
        pixels[(x - cx) ** 2 + (y - cy) ** 2 < 300] = (90, 65, 45)
    return Image.fromarray(pixels)


@dataclass(frozen=True)
class Prediction:
    label: str
    probabilities: dict
    familiarity: float
    familiar: bool
    model: str


class Predictor:
    def __init__(self, folder=BUNDLE, threads=0):
        folder = Path(folder)
        self.info = read_bundle(folder)
        self.classes = tuple(self.info["classes"])
        self.version = self.info["version"]
        self.network = Embedder(folder / "backbone.onnx", threads)
        self.head = Head.load(folder / "head.npz")
        self.novelty = Novelty.load(folder / "novelty.npz")
        self.self_test()

    def self_test(self):
        """Refuse to start when this machine does not reproduce the answer stored with the model."""
        expected = self.info["test_card"]
        found = list(self([drawn_leaf()])[0].probabilities.values())
        if not np.allclose(found, expected, atol=1e-3):
            raise BundleError(f"The model answers {found} to the test image, but {expected} when it was built.")

    def __call__(self, images):
        """Predict for a list of PIL images."""
        embeddings = self.network(np.stack([preprocess(image) for image in images]))
        probabilities = self.head.probabilities(embeddings)
        familiarity = self.novelty.p_value(embeddings)
        return [
            Prediction(
                label=self.classes[int(p.argmax())],
                probabilities={c: float(v) for c, v in zip(self.classes, p, strict=True)},
                familiarity=float(f),
                familiar=bool(f >= self.info["false_alarm"]),
                model=self.version,
            )
            for p, f in zip(probabilities, familiarity, strict=True)
        ]
