"""Measures a stored bundle on the field photographs, so that the decision rests on the files that would be served.

The bundle answers every photograph of the three partitions through the code of the service, from the original file to
the probabilities. Nothing is taken from an earlier evaluation. `gate` decides on the result.
"""

import hashlib
import io
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..config import load_params
from ..predict import PhotoError, Predictor, checksum, open_photo, read_bundle
from ..release import LIMITS, TARGETS, Refused
from ..scope import LABORATORY
from . import gate
from .collect import FOLDER
from .represent import machine

PACKAGE = Path(__file__).parents[1]
# everything that decides what is measured and how it is judged
CODE = ("api", "backbone", "bets", "classifiers", "images", "novelty", "predict", "scope")
CODE += ("shift/cost", "shift/gate", "shift/measure", "shift/selective")


@dataclass(frozen=True)
class Field:
    """Where the field photographs are, each named by its SHA-256, and which manifest and limits apply."""

    photographs: Path = FOLDER
    manifest: Path = TARGETS
    params: Path = LIMITS

    @property
    def rules(self):
        return load_params(self.params)["promotion"]

    def read(self, name):
        """The bytes of one photograph, if they have the checksum of the manifest."""
        try:
            content = (Path(self.photographs) / f"{name}.jpg").read_bytes()
        except OSError as error:
            raise Refused(f"A photograph of the manifest cannot be read: {error}") from error
        if hashlib.sha256(content).hexdigest() != name:
            raise Refused(f"The photograph {name}.jpg does not have the checksum of the manifest.")
        return content


def evaluator():
    """SHA-256 of the code that measures and decides, and the packages that compute the numbers."""
    code = hashlib.sha256()
    for name in CODE:
        code.update((PACKAGE / f"{name}.py").read_bytes())
    found = machine()
    return {"code": code.hexdigest(), "python": found["python"], "packages": found["packages"]}


def service_cost(bundle, field, names):
    """Latency and memory of the complete service for some of the photographs, in a process of its own."""
    chosen = names[:: max(1, len(names) // field.rules["timed"])][: field.rules["timed"]]
    paths = [str(Path(field.photographs) / f"{name}.jpg") for name in chosen]
    clean = {k: v for k, v in os.environ.items() if not k.startswith("POTATO_LEAF_") or k == "POTATO_LEAF_ROOT"}
    command = [sys.executable, "-m", "potato_leaf.shift.cost", str(bundle), *paths]
    # the two settings of the container image
    clean |= {"OPENBLAS_NUM_THREADS": "1", "MALLOC_MMAP_THRESHOLD_": "1048576"}
    done = subprocess.run(command, capture_output=True, text=True, env=clean)
    if done.returncode:
        raise Refused(f"The service could not be timed: {done.stderr.strip()[-500:]}")
    found = machine()
    return json.loads(done.stdout) | {"machine": {k: found[k] for k in ("processor", "cores", "system")}}


def measure(bundle, field):
    """The external evidence of one bundle. It names everything that the decision depends on."""
    info = read_bundle(bundle)
    names = gate.expected(field.manifest).names
    predictor = Predictor(bundle, threads=1, scope=LABORATORY)  # the threshold of the field is found afterwards

    def answer(name):
        try:
            return predictor([open_photo(io.BytesIO(field.read(name)))])[0]
        except PhotoError as error:
            raise Refused(f"The service refuses the photograph {name}.jpg: {error}") from error

    with ThreadPoolExecutor(os.cpu_count()) as pool:
        answers = list(pool.map(answer, names.tolist()))
    return gate.External(
        model=info["version"],
        bundle=checksum(Path(bundle) / "bundle.json"),
        manifest=checksum(field.manifest),
        rules=field.rules,
        evaluator=evaluator(),
        cost=service_cost(bundle, field, names),
        false_alarm=info["false_alarm"],
        photographs=names,
        probabilities=np.array([list(a.probabilities.values()) for a in answers], dtype=np.float64),
        familiarity=np.array([a.familiarity for a in answers], dtype=np.float64),
    )
