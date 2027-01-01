"""Settings from params.yaml, the paths shared by the pipeline stages, and content identifiers."""

import hashlib
import json
import os
from pathlib import Path

import yaml

ROOT = Path(os.environ.get("POTATO_LEAF_ROOT", Path.cwd()))
MANIFEST = ROOT / "data/manifest.csv"
RAW = ROOT / "data/raw"
PLANTVILLAGE = RAW / "plantvillage"
FIELD = RAW / "field"
BACKBONE = ROOT / "artifacts/backbone.onnx"
EMBEDDINGS = ROOT / "artifacts/embeddings.npz"
FEATURES = ROOT / "artifacts/features.npz"
EVIDENCE = ROOT / "artifacts/evidence"
BUNDLE = Path(os.environ.get("POTATO_LEAF_BUNDLE", ROOT / "artifacts/bundle"))
REGISTRY = ROOT / "registry"
RESULTS = ROOT / "results"


def load_params(path=None):
    with open(path or ROOT / "params.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def digest(value):
    """The SHA-256 checksum of the JSON form of a value."""
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def fingerprint(value):
    """A short name for a value. It tells recipes and models apart and protects nothing against a deliberate change."""
    return digest(value)[:12]


def source(module):
    """The text of one module of this package, so that a change of code changes the fingerprint."""
    return Path(__file__).with_name(f"{module}.py").read_text(encoding="utf-8")
