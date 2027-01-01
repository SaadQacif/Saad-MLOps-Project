"""The files around the code name the same version, and a release names every image by its digest."""

import hashlib
import json
import re
import runpy
import tarfile
import tomllib

import pytest

import potato_leaf
from potato_leaf.config import RESULTS, ROOT

VERSION = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]


def test_every_file_names_the_same_version():
    kustomize = (ROOT / "k8s/kustomization.yaml").read_text()
    assert kustomize.count(f"newTag: {VERSION}") == 2
    for name in ("docker-compose.yml", "tests/check_kubernetes.py", ".github/workflows/test.yml"):
        found = re.findall(r"potato-leaf-(?:app|mlflow):(\d[\d.]*)", (ROOT / name).read_text())
        assert found and set(found) == {VERSION}, name
    locked = tomllib.loads((ROOT / "uv.lock").read_text())["package"]
    assert [p["version"] for p in locked if p["name"] == "potato-leaf"] == [VERSION]
    assert potato_leaf.__version__ == VERSION, "Install the package again, its metadata are older than pyproject.toml."


def test_every_tool_from_elsewhere_is_pinned():
    """Actions by their commit and base images by their digest, so that nobody else can change what runs here."""
    for path in (ROOT / ".github/workflows").glob("*.yml"):
        for action in re.findall(r"uses: (\S+)", path.read_text()):
            assert action.startswith("./.github/") or re.fullmatch(r"[\w./-]+@[0-9a-f]{40}", action), action
    places = (
        "Dockerfile",
        "docker-compose.yml",
        "monitoring/server.yaml",
        ".github/workflows/test.yml",
        "tests/kind.yaml",
    )
    for path in places:
        for image in re.findall(r"(?:prom/prometheus|python|kindest/node):[\w.-]+\S*", (ROOT / path).read_text()):
            assert re.search(r"@sha256:[0-9a-f]{64}$", image), f"{image} in {path}"


def test_release_files(tmp_path):
    tested, digest = tmp_path / "tested", "sha256:" + "0" * 63
    tested.mkdir()
    (tested / "model").write_text("abc\n")
    (tested / "potato-leaf-model-abc.tar.gz").write_bytes(b"bundle")
    (tested / "evaluation.json").write_text((RESULTS / "evaluation.json").read_text())
    images = {
        f"potato-leaf-{x}": f"ghcr.io/owner/potato-leaf-{x}@{digest}{i}" for i, x in enumerate(("api", "app", "mlflow"))
    }
    (tmp_path / "images.txt").write_text("\n".join(images.values()))
    manifests = (
        "".join(f"        image: {name}:1\n" for name in images) + f"        image: prom/prometheus:v3@{digest}9\n"
    )
    write = runpy.run_path(str(ROOT / ".github/release.py"))["write"]
    write(tested, tmp_path / "images.txt", tmp_path / "out", manifests)

    written = (tmp_path / "out/kubernetes.yaml").read_text()
    assert re.findall(r"image: (\S+)", written)[:3] == list(images.values())
    sums = dict(reversed(line.split("  ")) for line in (tmp_path / "out/subjects.txt").read_text().splitlines())
    assert sums["kubernetes.yaml"] == hashlib.sha256(written.encode()).hexdigest()
    assert sums["ghcr.io/owner/potato-leaf-app"] == "0" * 63 + "1"
    right = json.loads((RESULTS / "evaluation.json").read_text())["models"]["network, all versions"]["color"][
        "accuracy"
    ]
    notes = (tmp_path / "out/notes.md").read_text()
    assert f"accuracy of the model is {100 * right['value']:.1f}% under leaf-grouped cross-validation" in notes
    study = (ROOT / "docs/research/report.md").read_text()
    first, second = re.search(r"balanced accuracy is ([\d.]+)% and ([\d.]+)%", notes).groups()
    assert f"| Baseline | Tanzania 2023 | photographs | {first} |" in study
    assert f"| Baseline | Tanzania 2025 | photographs | {second} |" in study
    pages = re.findall(r"/blob/v[\d.]+/(\S+\.md)\)", notes)
    assert len(pages) == 2 and all((ROOT / page).exists() for page in pages)
    assert images["potato-leaf-api"] in notes
    archive = tmp_path / f"out/potato-leaf-research-{VERSION}.tar.gz"
    assert sums[archive.name] == hashlib.sha256(archive.read_bytes()).hexdigest() and archive.name in notes
    with tarfile.open(archive) as packed:
        held = {name.split("/", 1)[1]: packed.extractfile(name).read() for name in packed.getnames()}
    needed = {"data/manifest.csv", "research/data/targets.csv", "research/params.yaml", "research/results/matrix.json"}
    needed |= {f"research/results/parts/{n}.npz" for n in ("mobilenet", "resnet50", "dinov2")}
    needed |= {str(p.relative_to(ROOT)) for p in (ROOT / "research/results").rglob("*") if p.is_file()}
    assert needed <= set(held) and all(held[name] == (ROOT / name).read_bytes() for name in needed)
    with pytest.raises(AssertionError):
        write(tested, tmp_path / "images.txt", tmp_path / "again", "image: potato-leaf-api:1\n")
