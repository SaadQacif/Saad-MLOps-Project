"""Settings from params.yaml and the paths shared by the pipeline stages."""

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
BUNDLE = Path(os.environ.get("POTATO_LEAF_BUNDLE", ROOT / "artifacts/bundle"))
RESULTS = ROOT / "results"


def load_params(path=None):
    with open(path or ROOT / "params.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)
