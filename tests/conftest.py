import numpy as np
import pytest
from PIL import Image

from potato_leaf.config import BUNDLE


@pytest.fixture(scope="session")
def predictor():
    if not (BUNDLE / "bundle.json").exists():
        pytest.skip("no trained bundle; run `dvc repro` first")
    from potato_leaf.predict import Predictor

    return Predictor()


@pytest.fixture
def leaf():
    """A green ellipse with brown spots on a grey sheet, 256 by 256 pixels."""
    rng = np.random.default_rng(0)
    y, x = np.mgrid[:256, :256]
    pixels = np.full((256, 256, 3), 140.0)
    inside = ((x - 128) / 80) ** 2 + ((y - 128) / 110) ** 2 < 1
    pixels[inside] = (60, 130, 50)
    for cx, cy in ((100, 90), (150, 150), (120, 190)):
        pixels[(x - cx) ** 2 + (y - cy) ** 2 < 120] = (90, 60, 40)
    pixels += rng.normal(0, 8, pixels.shape)
    return Image.fromarray(pixels.clip(0, 255).astype(np.uint8)), inside


@pytest.fixture
def store(tmp_path, monkeypatch):
    """MLflow with an empty store that no other test sees."""
    mlflow = pytest.importorskip("mlflow")
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    mlflow.set_tracking_uri(uri)
    yield mlflow
    mlflow.set_tracking_uri(None)
