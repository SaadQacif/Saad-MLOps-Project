"""The released model. The API, the web app and the tests all predict through `Predictor`.

A bundle is a folder with the network, the served classifier, the other classifiers, the familiarity check
and bundle.json. The last one records the class order, how the model was trained, a checksum of each file, and
the answer that the model gave to one drawn test image when it was built.
"""

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

from .backbone import Embedder
from .classifiers import Classifier
from .config import BUNDLE, fingerprint
from .images import preprocess
from .novelty import Novelty
from .scope import FIELD, LABORATORY, RECORD, SCOPES, NotCleared, threshold

FILES = ("backbone.onnx", "classifier.npz", "novelty.npz")  # and one file for each other classifier
# The largest photograph of each format. A decoder needs up to 8 bytes per pixel for a JPEG and 16 for a WebP.
MAX_PIXELS = {"JPEG": 50_000_000, "PNG": 16_000_000, "WEBP": 16_000_000}
MAX_RATIO = 8  # between the longer and the shorter side


class BundleError(Exception):
    """The bundle is incomplete, changed, or does not work on this machine."""


class PhotoError(ValueError):
    """The upload is not a photograph that the service accepts."""


def checksum(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def identity(info):
    """The name of a model, computed from everything that bundle.json says about it.

    The answer to the test image is left out, because its last digits differ between processors. The
    registry binds it to the model with a checksum of the whole description.
    """
    return fingerprint({k: v for k, v in info.items() if k not in ("version", "test_card")})


def read_bundle(folder):
    """Read bundle.json, compare every file with its checksum and the name with the content."""
    folder = Path(folder)
    try:
        info = json.loads((folder / "bundle.json").read_text(encoding="utf-8"))
        files = {*FILES, *info["others"].values()}
        if files != set(info["sha256"]):
            raise BundleError(f"bundle.json in {folder} does not list the files of the bundle.")
        changed = sorted(name for name in files if checksum(folder / name) != info["sha256"][name])
        name = identity(info)
        if info["version"] != name:
            raise BundleError(f"bundle.json in {folder} calls itself {info['version']}, but its content is {name}.")
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise BundleError(f"The bundle in {folder} cannot be read: {error!r}") from error
    if changed:
        raise BundleError(f"{', '.join(changed)} in {folder} does not match the checksum in bundle.json.")
    return info


def open_photo(file):
    """Open an upload as an image. Its size and shape are checked before any pixel is decoded.

    A large JPEG is decoded at a reduced size that still exceeds what the network needs.
    """
    try:
        image = Image.open(file, formats=tuple(MAX_PIXELS))
        # Many phones store a second picture, such as a depth map, in the same JPEG. Pillow calls this format MPO.
        limit = MAX_PIXELS["JPEG" if image.format == "MPO" else image.format]
        if image.width * image.height > limit:
            raise PhotoError(f"A photograph in this format may have {limit // 10**6} megapixels at most.")
        if max(image.size) > MAX_RATIO * min(image.size):
            raise PhotoError(f"One side of the photograph is more than {MAX_RATIO} times as long as the other.")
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
    familiarity: float  # p-value of the photograph, small when it is unlike the training photographs
    familiar: bool
    familiarity_bound: float  # the more careful p-value that the monitor bets on
    answered: bool  # the service gives a diagnosis: the photograph is familiar, and in the field the model is sure
    model: str
    others: dict  # what the other classifiers say about the same photograph; it never changes the answer

    @property
    def withheld(self):
        """Why there is no diagnosis, or None."""
        return None if self.answered else "unsure" if self.familiar else "unfamiliar"


def public(prediction):
    """The answer for the user. Without a diagnosis it names no class and no probability of any classifier."""
    found = asdict(prediction) | {"withheld": prediction.withheld}
    return found if prediction.answered else found | {"label": None, "probabilities": None, "others": None}


class Predictor:
    """A bundle that is ready to answer. In the scope `field` it starts only with a release record for that scope."""

    def __init__(self, folder=BUNDLE, threads=0, scope=None, record=RECORD):
        folder = Path(folder)
        self.info = read_bundle(folder)
        self.classes = tuple(self.info["classes"])
        self.version = self.info["version"]
        promised = os.environ.get("POTATO_LEAF_MODEL", self.version)  # the images name the model they were built for
        if promised != self.version:
            raise BundleError(f"This is model {self.version}, and model {promised} was to be served.")
        self.scope = scope or os.environ.get("POTATO_LEAF_SCOPE") or LABORATORY
        if self.scope not in SCOPES:
            raise BundleError(f"The scope {self.scope} is not one of {', '.join(SCOPES)}.")
        self.threshold = 0.0
        if self.scope == FIELD:
            try:
                self.threshold = threshold(record, self.version, checksum(folder / "bundle.json"))
            except NotCleared as error:
                raise BundleError(str(error)) from error
        self.network = Embedder(folder / "backbone.onnx", threads)
        self.classifier = Classifier.load(folder / "classifier.npz")
        self.others = {kind: Classifier.load(folder / file) for kind, file in self.info["others"].items()}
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
        probabilities = self.classifier.probabilities(embeddings)
        familiarity, bound = self.novelty.p_value(embeddings), self.novelty.bound(embeddings)
        others = {kind: model.probabilities(embeddings) for kind, model in self.others.items()}

        def named(p):
            return {c: float(v) for c, v in zip(self.classes, p, strict=True)}

        return [
            Prediction(
                label=self.classes[int(p.argmax())],
                probabilities=named(p),
                familiarity=float(f),
                familiar=bool(f >= self.info["false_alarm"]),
                familiarity_bound=float(b),
                answered=bool(f >= self.info["false_alarm"] and p.max() >= self.threshold),
                model=self.version,
                others={kind: named(q[i]) for kind, q in others.items()},
            )
            for i, (p, f, b) in enumerate(zip(probabilities, familiarity, bound, strict=True))
        ]
