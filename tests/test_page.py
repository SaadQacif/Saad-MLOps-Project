"""The page in the browser gives the same answers and alarms as the service."""

import json
import shutil
import subprocess

import numpy as np
import pytest
from PIL import Image

from potato_leaf.bets import Watch
from potato_leaf.config import BUNDLE, PLANTVILLAGE, ROOT, load_params
from potato_leaf.data import load_manifest, photo_path
from potato_leaf.images import preprocess
from potato_leaf.release import CONDITIONS, Decision, Evidence, Refused, Registry

WEB = ROOT / "web"
pytestmark = [
    pytest.mark.artifacts,
    pytest.mark.skipif(not (BUNDLE.exists() and PLANTVILLAGE.exists()), reason="run `dvc repro` first"),
    pytest.mark.skipif(
        not (shutil.which("node") and (WEB / "node_modules").exists()), reason="run `npm ci --prefix web` first"
    ),
]


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    from potato_leaf import page, release

    folder = tmp_path_factory.mktemp("page")
    registry = Registry(folder / "registry", folder / ".env")
    with pytest.raises(Refused, match="No model"):
        page.write_page(folder / "site", registry)
    recipe, truth = json.loads((BUNDLE / "bundle.json").read_text())["recipe"], release.true_labels()
    evidence = Evidence(
        recipe,
        release.protocol(load_params()),
        np.array(list(truth)),
        np.array(list(truth.values())),
        np.ones((len(truth), len(CONDITIONS))),
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(release, "decide", lambda *_: Decision(True))
        registry.propose(BUNDLE, evidence, {})
    page.write_page(folder / "site", registry)
    return folder / "site"


def run(site, images):
    return subprocess.run(["node", str(WEB / "check.mjs"), str(site), str(images)], capture_output=True, text=True)


def write_images(folder, images, stream=()):
    folder.mkdir()
    listed = []
    for i, image in enumerate(images):
        (folder / f"{i}.rgb").write_bytes(np.asarray(image.convert("RGB")).tobytes())
        listed.append({"file": f"{i}.rgb", "width": image.width, "height": image.height})
    (folder / "list.json").write_text(json.dumps({"images": listed, "stream": list(stream)}))
    return folder


def falls(predictor, image, side=8):
    """How far the log odds of the answer fall when a square around each part is covered, on average."""

    def odds(batch):
        p = predictor.classifier.probabilities(predictor.network(batch))
        return np.log(p[:, k]) - np.log(np.delete(p, k, axis=1).sum(axis=1))

    whole = preprocess(image)[None]
    k = predictor.classifier.probabilities(predictor.network(whole))[0].argmax()
    places = [(28 * i, 28 * j) for i in range(side - 1) for j in range(side - 1)]
    covered = np.repeat(whole, len(places), axis=0)
    for photograph, (y, x) in zip(covered, places, strict=True):
        photograph[:, y : y + 56, x : x + 56] = 0
    fall = (odds(whole) - odds(covered)).reshape(side - 1, side - 1)
    parts = [fall[max(i - 1, 0) : i + 1, max(j - 1, 0) : j + 1].mean() for i in range(side) for j in range(side)]
    return [float(part) for part in parts]


def test_the_page_answers_like_the_service(site, tmp_path, predictor, leaf):
    rows = load_manifest().groupby("label").sample(6, random_state=3).itertuples()
    images = [Image.open(photo_path(row, "color")) for row in rows]
    # larger, smaller, wide and tall photographs, which are resized in different ways
    sizes = ((901, 611), (224, 300), (90, 71), (223, 640), (224, 224), (1100, 900), (300, 1200))
    images += [leaf[0].resize(size, Image.Resampling.LANCZOS) for size in sizes]
    stream = np.random.default_rng(0).uniform(0.0005, 1, 200) ** 3
    done = run(site, write_images(tmp_path / "images", images, stream))
    assert done.returncode == 0, done.stderr
    found, expected = json.loads(done.stdout), predictor(images)
    for ours, theirs in zip(found["answers"], expected, strict=True):
        assert ours["probabilities"] == pytest.approx(theirs.probabilities, abs=1e-4)
        assert ours["familiarity"] == pytest.approx(theirs.familiarity, abs=5e-3)
        assert ours["familiarity_bound"] == pytest.approx(theirs.familiarity_bound, abs=2e-2)
        assert list(ours["others"]) == list(theirs.others)
        for kind, probabilities in theirs.others.items():
            assert ours["others"][kind] == pytest.approx(probabilities, abs=1e-2)
        assert (ours["label"], ours["familiar"], ours["model"]) == (theirs.label, theirs.familiar, theirs.model)

    assert found["falls"] == pytest.approx(falls(predictor, images[0]), abs=1e-3)
    watch, alarms = Watch(load_params()["monitor"]["mean_run"]), 0
    for p, step in zip(stream, found["watch"], strict=True):
        alarm = bool(watch.add(p)[0])
        alarms += alarm
        assert step["alarm"] == alarm
        if not alarm:
            assert step["level"] == pytest.approx(watch.level[0])
    assert alarms, "The stream was meant to raise an alarm."


def test_the_page_refuses_a_changed_file(site, tmp_path):
    images = write_images(tmp_path / "images", [])
    changed = shutil.copytree(site, tmp_path / "site")
    content = bytearray((changed / "arrays.bin").read_bytes())
    content[1000] ^= 1
    (changed / "arrays.bin").write_bytes(content)
    assert "does not match its checksum" in run(changed, images).stderr
    page = json.loads((site / "model.json").read_text())
    page["test_card"] = page["test_card"][::-1]
    shutil.copy(site / "arrays.bin", changed)
    (changed / "model.json").write_text(json.dumps(page))
    assert "does not repeat its stored answer" in run(changed, images).stderr
