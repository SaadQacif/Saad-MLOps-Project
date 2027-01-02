"""The released bundle, as the API and the evaluation see it."""

import io
import json
import shutil
import subprocess
import sys
import threading
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from potato_leaf import CLASSES
from potato_leaf.api import create_app
from potato_leaf.config import BUNDLE, EMBEDDINGS, PLANTVILLAGE, load_params
from potato_leaf.data import load_manifest, photo_path
from potato_leaf.images import preprocess
from potato_leaf.monitor import check_photographs, read_log
from potato_leaf.predict import BundleError, Predictor, drawn_leaf, open_photo

pytestmark = pytest.mark.artifacts
PEAK = """
import resource, sys
from potato_leaf.predict import PhotoError, open_photo, preprocess
def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
before = peak()
try:
    preprocess(open_photo(sys.argv[1]))
except PhotoError:
    pass
print(peak() - before)
"""
EXPECTED = [-0.1877, 0.4819, 0.0449, 0.8104, 0.3998, 0.9252, -0.9192, 0.2402, -0.7587]


@pytest.fixture
def client(predictor, tmp_path):
    http = create_app(predictor, tmp_path / "log.jsonl", diagnostics=True).test_client()
    return http, tmp_path / "log.jsonl"


def encode(image, format="PNG", **options):
    data = io.BytesIO()
    image.save(data, format, **options)
    return data.getvalue()


def send(client, content, path="/predict", **headers):
    return client.post(path, data={"image": (io.BytesIO(content), "leaf")}, headers=headers)


def metric(client, name):
    lines = client.get("/metrics").get_data(as_text=True).splitlines()
    return float(next(x for x in lines if x.startswith(f"potato_leaf_{name}")).split()[-1])


@pytest.mark.skipif(not PLANTVILLAGE.exists(), reason="photographs not downloaded")
def test_service_gives_the_probabilities_of_the_evaluated_model(client, predictor):
    """Sixty photographs through HTTP, compared with the embeddings used for training."""
    manifest = load_manifest()
    rows = manifest.groupby("label").sample(20, random_state=0)
    with np.load(EMBEDDINGS) as arrays:
        expected = predictor.classifier.probabilities(arrays["color"][rows.index])
        familiarity = predictor.novelty.p_value(arrays["color"][rows.index])
        others = {k: m.probabilities(arrays["color"][rows.index]) for k, m in predictor.others.items()}
    right = 0
    for i, (row, p, f) in enumerate(zip(rows.itertuples(), expected, familiarity, strict=True)):
        with open(photo_path(row, "color"), "rb") as photo:
            body = client[0].post("/diagnostics", data={"image": (photo, "leaf.jpg")}).get_json()
        answer = body["diagnostics"]
        assert body["label"] == (answer["label"] if answer["answered"] else None)
        np.testing.assert_allclose([answer["probabilities"][c] for c in CLASSES], p, atol=1e-4)
        assert abs(answer["familiarity"] - f) < 0.01
        assert set(answer["others"]) == {"svm", "mlp", "forest"}
        for kind, found in answer["others"].items():
            # one split of the forest may turn on the last digit of an embedding
            np.testing.assert_allclose([found[c] for c in CLASSES], others[kind][i], atol=0.02)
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


def test_answer_has_the_documented_fields(client, predictor, leaf, monkeypatch):
    http, log = client
    monkeypatch.setitem(predictor.info, "false_alarm", 0.0)  # the drawn leaf counts as familiar
    answer = send(http, encode(leaf[0]))
    assert answer.status_code == 200
    body = answer.get_json()
    fields = {"id", "label", "probabilities", "familiarity", "familiar", "familiarity_bound", "answered", "model"}
    assert set(body) == fields | {"others", "withheld"}
    assert body["answered"] and body["familiar"] and body["withheld"] is None
    assert body["familiarity"] < body["familiarity_bound"] <= 1
    assert abs(sum(body["probabilities"].values()) - 1) < 1e-6
    assert body["label"] in CLASSES
    assert log.read_text().startswith('{"time": "20')  # so that `sort` merges the logs of several replicas
    record = json.loads(log.read_text())
    assert record["label"] == body["label"]
    assert set(record) == {"time", *body} - {"withheld"}


def test_an_answer_without_a_diagnosis_reveals_no_output_of_any_classifier(client, predictor, leaf, monkeypatch):
    """Unfamiliar photographs, and familiar ones below the threshold of a release for the field."""
    http, log = client
    noise = Image.fromarray(np.random.default_rng(0).integers(0, 256, (256, 256, 3), dtype=np.uint8))
    for image, false_alarm, threshold, reason in ((noise, 0.01, 0.0, "unfamiliar"), (leaf[0], 0.0, 1.1, "unsure")):
        monkeypatch.setitem(predictor.info, "false_alarm", false_alarm)
        monkeypatch.setattr(predictor, "threshold", threshold)
        answer = send(http, encode(image))
        body, text = answer.get_json(), answer.get_data(as_text=True)
        assert (body["answered"], body["withheld"]) == (False, reason)
        assert body["label"] is body["probabilities"] is body["others"] is None
        assert not any(name in text for name in CLASSES)
        known = json.loads(log.read_text().splitlines()[-1])  # the operator can measure the accuracy later
        assert known["id"] == body["id"] and known["label"] in CLASSES and not known["answered"]
        research = send(http, encode(image), "/diagnostics").get_json()
        assert research["label"] is None and research["diagnostics"]["label"] == known["label"]
        assert metric(http, f'withheld_total{{reason="{reason}"}}') == 2
    lines = http.get("/metrics").get_data(as_text=True).splitlines()
    assert {x.split("label=")[1].split('"')[1] for x in lines if x.startswith("potato_leaf_answers_total")} == {"none"}


def test_diagnostics_have_to_be_switched_on(predictor, leaf, tmp_path, monkeypatch):
    content = encode(leaf[0])
    for value, code in (("", 404), ("0", 404), ("1", 200)):
        monkeypatch.setenv("POTATO_LEAF_DIAGNOSTICS", value)
        http = create_app(predictor, tmp_path / "log.jsonl", token="secret").test_client()
        allowed = {"Authorization": "Bearer secret"}
        assert send(http, content, "/diagnostics", **allowed).status_code == code
        assert send(http, content, "/diagnostics").status_code == (401 if code == 200 else 404)


def test_images_that_are_not_leaves_are_flagged(predictor):
    rng = np.random.default_rng(0)
    noise = [Image.fromarray(rng.integers(0, 256, (n, n, 3), dtype=np.uint8)) for n in (100, 224, 256, 700)]
    flat = [Image.new("RGB", (256, 256), color) for color in ("white", "black", "green", "saddlebrown")]
    assert not any(p.familiar for p in predictor(noise + flat))


def test_uploads_that_are_not_photographs_are_refused(client):
    http, log = client
    assert http.post("/predict").status_code == 400
    photo = encode(Image.new("RGB", (400, 400), "green"), "JPEG")
    for content in (b"", b"not a photo", photo[:200], encode(Image.new("RGB", (50, 50)), "GIF")):
        assert send(http, content).status_code == 400
    assert send(http, b"0" * (15 * 2**20 + 1)).status_code == 413
    assert metric(http, 'refused_total{reason="photo"}') == 5
    assert metric(http, 'refused_total{reason="size"}') == 1
    assert not log.exists()


def test_a_small_file_with_too_many_pixels_is_refused_before_decoding(client, monkeypatch):
    """A flat image of 60 megapixels fits in a small file and would take 180 MB in memory."""
    flat = Image.new("1", (10000, 6000))
    contents = {encode(flat, "PNG"): "16 megapixels", encode(flat.convert("L"), "JPEG", quality=1): "50 megapixels"}
    contents[encode(Image.new("1", (1, 10000)), "PNG")] = "8 times as long"
    contents[encode(Image.new("1", (9000, 1000)), "PNG")] = "8 times as long"
    monkeypatch.setattr("PIL.ImageFile.ImageFile.load", lambda _: pytest.fail("The pixels were decoded."))
    for content, reason in contents.items():
        assert len(content) < 1_000_000
        answer = send(client[0], content)
        assert answer.status_code == 400
        assert reason in answer.get_json()["error"]


@pytest.mark.parametrize(
    ("mode", "size", "options"),
    [
        ("CMYK", 7071, {"format": "JPEG", "progressive": True, "subsampling": 0}),
        ("RGBA", 4000, {"format": "WEBP"}),
        ("RGBA", 4000, {"format": "PNG"}),
        ("RGB", 10000, {"format": "WEBP"}),
    ],
)
def test_the_most_expensive_photographs_stay_within_the_memory(mode, size, options, tmp_path):
    """The peak in a process of its own. docs/operations.md adds these numbers up to the limit of the container."""
    Image.new(mode, (size, size)).save(tmp_path / "photo", **options)
    done = subprocess.run([sys.executable, "-c", PEAK, tmp_path / "photo"], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert float(done.stdout) < 420


def test_a_phone_photograph_with_a_second_picture_is_answered(client, leaf):
    """Phones store depth or brightness maps after the photograph. Only the photograph counts."""
    photo, extra = leaf[0].convert("RGB"), Image.new("RGB", (64, 64), "red")
    alone = encode(photo, "JPEG", quality=95)
    both = encode(photo, "MPO", quality=95, save_all=True, append_images=[extra])
    assert Image.open(io.BytesIO(both)).format == "MPO"
    first, second = (send(client[0], content).get_json() for content in (alone, both))
    assert first["probabilities"] == second["probabilities"]


def test_a_large_photograph_gives_the_same_answer_when_it_is_decoded_at_reduced_size(predictor, leaf):
    content = encode(leaf[0].resize((6000, 6000), Image.Resampling.BICUBIC), "JPEG", quality=95)
    reduced = open_photo(io.BytesIO(content))
    assert max(reduced.size) < 2000
    full, quick = predictor([Image.open(io.BytesIO(content)), reduced])
    np.testing.assert_allclose(list(quick.probabilities.values()), list(full.probabilities.values()), atol=0.02)


def test_token(predictor, leaf, tmp_path):
    http = create_app(predictor, tmp_path / "log.jsonl", token="secret").test_client()
    photo = encode(leaf[0])
    assert send(http, photo).status_code == 401
    assert send(http, photo, Authorization="Bearer wrong").status_code == 401
    assert send(http, photo, Authorization="Bearer secret").status_code == 200
    assert http.get("/health").status_code == 200


def test_a_full_service_answers_at_once_that_it_is_busy(predictor, leaf, tmp_path, monkeypatch):
    monkeypatch.setattr("potato_leaf.api.WAIT", 0.05)
    started, finish = threading.Event(), threading.Event()

    class Slow:
        version, scope, classes, others = predictor.version, predictor.scope, predictor.classes, predictor.others

        def __call__(self, images):
            started.set()
            finish.wait(10)
            return predictor(images)

    app, photo, answers = create_app(Slow(), tmp_path / "log.jsonl", slots=1), encode(leaf[0]), []
    first = threading.Thread(target=lambda: answers.append(send(app.test_client(), photo)))
    first.start()
    started.wait(10)
    refused = send(app.test_client(), photo)
    assert refused.status_code == 503
    assert refused.headers["Retry-After"] == "2"
    assert app.test_client().get("/health").status_code == 200
    monkeypatch.setattr("potato_leaf.api.STUCK", 0.0)
    assert app.test_client().get("/health").status_code == 503
    finish.set()
    first.join()
    assert answers[0].status_code == 200
    assert send(app.test_client(), photo).status_code == 200
    assert app.test_client().get("/health").status_code == 200


def test_an_error_inside_the_model_is_counted_and_frees_its_slot(predictor, leaf, tmp_path):
    class Broken:
        version, scope, classes, others = predictor.version, predictor.scope, predictor.classes, predictor.others

        def __call__(self, images):
            raise RuntimeError("the model failed")

    http = create_app(Broken(), tmp_path / "log.jsonl", slots=1).test_client()
    for _ in range(3):
        answer = send(http, encode(leaf[0]))
        assert answer.status_code == 500
        assert "the model failed" not in answer.get_data(as_text=True)
    assert metric(http, 'failures_total{place="predict"}') == 3


def test_answers_continue_when_the_log_cannot_be_written(predictor, leaf, tmp_path):
    http = create_app(predictor, tmp_path / "missing" / "log.jsonl").test_client()
    assert send(http, encode(leaf[0])).status_code == 200
    assert metric(http, 'failures_total{place="log"}') == 1


def test_disagreement_between_the_classifiers_is_counted(predictor, leaf, tmp_path):
    class Divided:
        version, scope, classes, others = predictor.version, predictor.scope, predictor.classes, predictor.others

        def __call__(self, images):
            (answer,) = predictor(images)
            other = {c: float(c != answer.label) / 2 for c in self.classes}
            return [replace(answer, others={"svm": other, "mlp": answer.probabilities, "forest": other})]

    http = create_app(Divided(), tmp_path / "log.jsonl").test_client()
    for _ in range(2):
        assert send(http, encode(leaf[0])).status_code == 200
    counts = [metric(http, f'disagreements_total{{classifier="{kind}"}}') for kind in ("svm", "mlp", "forest")]
    assert counts == [2, 0, 2]


def test_the_service_reports_a_change_of_photographs(client):
    """Drawings instead of leaves raise the alarm within a dozen uploads, in the service and from its log."""
    http, log = client
    rng = np.random.default_rng(0)
    assert metric(http, "change_alarms_total") == 0
    for _ in range(12):
        assert send(http, encode(Image.fromarray(rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)))).status_code == 200
    assert metric(http, "change_alarms_total") >= 1
    report = check_photographs(read_log(log), load_params()["monitor"])
    assert report["alarms"] == metric(http, "change_alarms_total")
    assert report["unfamiliar"] == report["withheld"] == 12 and report["answers"] == {}


def test_a_bundle_that_was_changed_or_does_not_work_here_is_refused(tmp_path):
    shutil.copytree(BUNDLE, tmp_path / "a")
    info = json.loads((tmp_path / "a/bundle.json").read_text())
    renamed = info["sha256"] | {
        "classifier.npz": info["sha256"]["svm.npz"],
        "svm.npz": info["sha256"]["classifier.npz"],
    }
    (tmp_path / "a/bundle.json").write_text(json.dumps(info | {"sha256": renamed}))
    with pytest.raises(BundleError, match="calls itself"):
        Predictor(tmp_path / "a")
    (tmp_path / "a/bundle.json").write_text(json.dumps(info | {"test_card": [0.2, 0.3, 0.5]}))
    with pytest.raises(BundleError, match="test image"):
        Predictor(tmp_path / "a")
    with open(tmp_path / "a/classifier.npz", "ab") as f:
        f.write(b"x")
    with pytest.raises(BundleError, match="checksum"):
        Predictor(tmp_path / "a")
    (tmp_path / "a/novelty.npz").unlink()
    with pytest.raises(BundleError, match="cannot be read"):
        Predictor(tmp_path / "a")


def test_another_model_than_the_promised_one_is_refused(monkeypatch):
    monkeypatch.setenv("POTATO_LEAF_MODEL", "0123456789ab")
    with pytest.raises(BundleError, match="was to be served"):
        Predictor()


def test_preprocessing_has_not_changed():
    """Values recorded for the drawn test image: the mean and spread of each channel, and three pixels."""
    x = preprocess(drawn_leaf())
    assert (x.dtype, x.shape) == (np.float32, (3, 224, 224))
    found = [*x.mean(axis=(1, 2)), *x.std(axis=(1, 2)), *x[:, 60, 90]]
    np.testing.assert_allclose(found, EXPECTED, atol=2e-3)
