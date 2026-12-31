"""The training recipes that are measured, recorded and compared with each other.

A recipe says which numbers a classifier reads, which kind of classifier it is, which versions of the
photographs it learns from, and with which settings. `released` was chosen before the comparison. The other
recipes are its challengers, and the release rules decide whether one of them may take its place.
"""

from dataclasses import dataclass

from .classifiers import KINDS
from .config import fingerprint, source


@dataclass(frozen=True)
class Recipe:
    name: str  # in results/evaluation.json
    title: str
    source: str  # "network" for the embeddings, "descriptors" for the measured descriptors
    classifier: str
    versions: tuple
    settings: dict
    identity: str


def recipes(params):
    """All recipes by the name of their evidence file."""
    train, network = params["train"], tuple(params["train"]["versions"])
    found = {}

    def add(file, name, title, source_="network", classifier=train["classifier"], versions=network, **changed):
        settings = params["classifiers"] | {classifier: params["classifiers"][classifier] | changed}
        parts = [classifier, settings[classifier], versions, train["seed"], source("classifiers")]
        if source_ == "network":
            parts += [params["backbone"], params["novelty"], source("images"), source("novelty")]
        else:
            parts += [source("features")]
        found[file] = Recipe(name, title, source_, classifier, tuple(versions), settings, fingerprint(parts))

    kinds = {"linear": "linear layer", "svm": "SVM", "mlp": "MLP", "forest": "random forest"}
    add("released", "network, all versions", "MobileNet with a linear layer")
    for kind in KINDS:
        if kind != train["classifier"]:
            add(
                kind,
                f"network, {kind}",
                f"MobileNet with {'an' if kind != 'forest' else 'a'} {kinds[kind]}",
                classifier=kind,
            )
    versions = tuple(params["descriptors"]["versions"])
    for file, name, kind in (
        ("descriptors", "descriptors", "svm"),
        ("descriptors_mlp", "descriptors, mlp", "mlp"),
        ("descriptors_forest", "descriptors, forest", "forest"),
    ):
        title = f"Descriptors with {'an' if kind != 'forest' else 'a'} {kinds[kind]}"
        add(file, name, title, "descriptors", kind, versions)
    add("color_only", "network, color only", "MobileNet, original photographs only", versions=("color",))
    plain = tuple(v for v in network if v != "camera")
    add("no_camera", "network, no camera changes", "MobileNet, without the camera changes", versions=plain)
    add("stronger_penalty", "network, stronger penalty", "MobileNet, ten times the penalty", alpha=1000)
    return found
