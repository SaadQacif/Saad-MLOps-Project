import io

import numpy as np
import pytest
from PIL import Image

from potato_leaf.config import PLANTVILLAGE, ROOT
from potato_leaf.data import load_manifest, photo_path

pytestmark = pytest.mark.artifacts


@pytest.fixture
def app(predictor):
    testing = pytest.importorskip("streamlit.testing.v1")
    return testing.AppTest.from_file(str(ROOT / "src/potato_leaf/app.py"), default_timeout=60).run()


@pytest.mark.skipif(not PLANTVILLAGE.exists(), reason="photographs not downloaded")
def test_app_names_the_disease(app):
    row = next(load_manifest().query("label == 'late_blight'").itertuples())
    app.file_uploader[0].upload("leaf.jpg", photo_path(row, "color").read_bytes(), "image/jpeg").run()
    assert not app.exception
    assert app.metric[0].value == "Late blight"
    assert not app.warning


def test_app_gives_no_answer_for_an_unfamiliar_photograph(app):
    data = io.BytesIO()
    Image.fromarray(np.random.default_rng(0).integers(0, 256, (256, 256, 3), dtype=np.uint8)).save(data, "PNG")
    app.file_uploader[0].upload("noise.png", data.getvalue(), "image/png").run()
    assert not app.exception
    assert app.metric[0].value == "No reliable answer"
    assert len(app.warning) == 1
