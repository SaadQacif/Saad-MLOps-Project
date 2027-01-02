"""The web app, with a real service behind it."""

import io
import json
import threading
import urllib.request

import numpy as np
import pytest
from PIL import Image
from werkzeug.serving import make_server

from potato_leaf.api import create_app
from potato_leaf.client import NoAnswer, ask
from potato_leaf.config import PLANTVILLAGE, ROOT
from potato_leaf.data import load_manifest, photo_path

pytestmark = pytest.mark.artifacts


@pytest.fixture
def service(predictor, tmp_path, monkeypatch):
    log = tmp_path / "log.jsonl"
    server = make_server("127.0.0.1", 0, create_app(predictor, log, token="secret"), threaded=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setenv("POTATO_LEAF_API", url)
    monkeypatch.setenv("POTATO_LEAF_TOKEN", "secret")
    yield url, log
    server.shutdown()


@pytest.fixture
def app(service):
    testing = pytest.importorskip("streamlit.testing.v1")
    return testing.AppTest.from_file(str(ROOT / "src/potato_leaf/app.py"), default_timeout=60).run()


def noise():
    data = io.BytesIO()
    Image.fromarray(np.random.default_rng(0).integers(0, 256, (256, 256, 3), dtype=np.uint8)).save(data, "PNG")
    return data.getvalue()


@pytest.mark.skipif(not PLANTVILLAGE.exists(), reason="photographs not downloaded")
def test_app_names_the_disease_and_the_service_records_it(app, service):
    row = next(load_manifest().query("label == 'late_blight'").itertuples())
    app.file_uploader[0].upload("leaf.jpg", photo_path(row, "color").read_bytes(), "image/jpeg").run()
    assert not app.exception
    assert app.metric[0].value == "Late blight"
    assert not app.warning
    assert list(app.table[0].value.index) == ["SVM", "MLP", "Random forest"]
    url, log = service
    assert json.loads(log.read_text())["label"] == "late_blight"
    metrics = urllib.request.urlopen(f"{url}/metrics").read().decode()
    assert 'potato_leaf_answers_total{familiar="true",label="late_blight"} 1.0' in metrics


def test_app_gives_no_answer_for_an_unfamiliar_photograph(app):
    app.file_uploader[0].upload("noise.png", noise(), "image/png").run()
    assert not app.exception
    assert app.metric[0].value == "No diagnosis"
    assert len(app.warning) == 1
    assert not app.table and not app.expander
    assert not any(name in str(app.main) for name in ("Early blight", "Late blight", "Healthy"))


def test_app_repeats_why_the_service_refused(app):
    app.file_uploader[0].upload("text.png", b"not a photograph", "image/png").run()
    assert not app.exception
    assert "not a readable" in app.error[0].value
    assert not app.metric


def test_client_explains_every_failure(service, monkeypatch):
    assert ask(noise())["withheld"] == "unfamiliar"
    with pytest.raises(NoAnswer, match="access token"):
        ask(noise(), token="wrong")
    with pytest.raises(NoAnswer, match="could not answer"):
        ask(noise(), url=f"{service[0]}/nowhere")
    with pytest.raises(NoAnswer, match="cannot be reached"):
        ask(noise(), url="http://127.0.0.1:9")
