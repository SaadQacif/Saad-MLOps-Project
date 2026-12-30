"""The released model. The API, the web app and the tests all predict through `Predictor`.

A bundle is a folder with the network, the classifier, the novelty model and bundle.json, which
records the class order, where the model came from and a checksum of each file.
"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .backbone import Embedder
from .config import BUNDLE
from .head import Head
from .images import preprocess
from .novelty import Novelty

FILES = ("backbone.onnx", "head.npz", "novelty.npz")


def checksum(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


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
        self.info = json.loads((folder / "bundle.json").read_text(encoding="utf-8"))
        for name in FILES:
            if checksum(folder / name) != self.info["sha256"][name]:
                raise RuntimeError(f"{name} does not match the checksum in bundle.json.")
        self.classes = tuple(self.info["classes"])
        self.version = self.info["version"]
        self.network = Embedder(folder / "backbone.onnx", threads)
        self.head = Head.load(folder / "head.npz")
        self.novelty = Novelty.load(folder / "novelty.npz")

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
