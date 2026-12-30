"""The released bundle, as the API and the evaluation see it."""

import io
import json

import numpy as np
import pytest
from PIL import Image

from potato_leaf import CLASSES
from potato_leaf.config import EMBEDDINGS, PLANTVILLAGE
from potato_leaf.data import load_manifest, photo_path

pytestmark = pytest.mark.artifacts


@pytest.fixture
def client(predictor, tmp_path):
    from potato_leaf.api import create_app

    app = create_app(predictor, tmp_path / "log.jsonl")
    app.config["TESTING"] = True
    return app.test_client(), tmp_path / "log.jsonl"


def send(client, image, format="PNG"):
    data = io.BytesIO()
    image.save(data, format)
    data.seek(0)
    return client.post("/predict", data={"image": (data, "leaf.png")})


@pytest.mark.skipif(not PLANTVILLAGE.exists(), reason="photographs not downloaded")
def test_service_gives_the_probabilities_of_the_evaluated_model(client, predictor):
    """Sixty photographs through HTTP, compared with the embeddings used for training."""
    manifest = load_manifest()
    rows = manifest.groupby("label").sample(20, random_state=0)
    with np.load(EMBEDDINGS) as arrays:
        expected = predictor.head.probabilities(arrays["color"][rows.index])
        familiarity = predictor.novelty.p_value(arrays["color"][rows.index])
    right = 0
    for row, p, f in zip(rows.itertuples(), expected, familiarity, strict=True):
        with open(photo_path(row, "color"), "rb") as photo:
            answer = client[0].post("/predict", data={"image": (photo, "leaf.jpg")}).get_json()
        np.testing.assert_allclose([answer["probabilities"][c] for c in CLASSES], p, atol=1e-4)
        assert abs(answer["familiarity"] - f) < 0.01
        assert answer["label"] == CLASSES[p.argmax()]
        right += answer["label"] == row.label
    assert right >= 58


def test_answer_does_not_depend_on_the_batch(predictor, leaf):
    images = [leaf[0], leaf[0].transpose(Image.Transpose.ROTATE_90), Image.new("RGB", (64, 64), "green")]
    together = predictor(images)
    for alone, one in zip(together, images, strict=True):
        np.testing.assert_allclose(
            list(predictor([one])[0].probabilities.values()), list(alone.probabilities.values()), atol=1e-5
        )


def test_answer_has_the_documented_fields(client, leaf):
    http, log = client
    answer = send(http, leaf[0])
    assert answer.status_code == 200
    body = answer.get_json()
    assert set(body) == {"label", "probabilities", "familiarity", "familiar", "model"}
    assert abs(sum(body["probabilities"].values()) - 1) < 1e-6
    assert body["label"] in CLASSES
    record = json.loads(log.read_text())
    assert record["label"] == body["label"]
    assert set(record) == {"time", *body}


def test_images_that_are_not_leaves_are_flagged(predictor):
    rng = np.random.default_rng(0)
    noise = [Image.fromarray(rng.integers(0, 256, (n, n, 3), dtype=np.uint8)) for n in (100, 224, 256, 700)]
    flat = [Image.new("RGB", (256, 256), color) for color in ("white", "black", "green", "saddlebrown")]
    assert not any(p.familiar for p in predictor(noise + flat))


def test_bad_uploads_are_refused(client):
    http, log = client
    assert http.post("/predict").status_code == 400
    assert http.post("/predict", data={"image": (io.BytesIO(b"not a photo"), "a.jpg")}).status_code == 400
    buffer = io.BytesIO()
    Image.new("RGB", (400, 400), "green").save(buffer, "JPEG")
    cut = io.BytesIO(buffer.getvalue()[:200])
    assert http.post("/predict", data={"image": (cut, "a.jpg")}).status_code == 400
    big = io.BytesIO(b"0" * (15 * 1024 * 1024 + 1))
    assert http.post("/predict", data={"image": (big, "a.jpg")}).status_code == 413
    assert not log.exists()


def test_health_and_metrics(client, leaf, predictor):
    http, _ = client
    send(http, leaf[0])
    assert http.get("/health").get_json()["model"] == predictor.version
    assert 'predictions_total{familiar="' in http.get("/metrics").get_data(as_text=True)


def test_a_changed_file_is_refused(predictor, tmp_path):
    import shutil

    from potato_leaf.config import BUNDLE
    from potato_leaf.predict import Predictor

    shutil.copytree(BUNDLE, tmp_path / "bundle")
    with open(tmp_path / "bundle/head.npz", "ab") as f:
        f.write(b"x")
    with pytest.raises(RuntimeError, match="checksum"):
        Predictor(tmp_path / "bundle")
