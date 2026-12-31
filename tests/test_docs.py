"""The results quoted in the README and in docs/ are the ones in results/."""

import json
import re

import pytest

from potato_leaf.config import RESULTS, ROOT, load_params
from potato_leaf.novelty import simultaneous_bounds
from potato_leaf.release import evidence_needed


def percent(value):
    return f"{100 * value + 1e-9:.1f}"


def span(entry):
    return f"{percent(entry['low'])} to {percent(entry['high'])}"


def interval(entry):
    return f"{percent(entry['value'])} ({span(entry)})"


def page(name):
    return (ROOT / name).read_text(encoding="utf-8")


MODELS = {
    "MobileNet with a linear layer (served)": "network, all versions",
    "MobileNet with an SVM": "network, svm",
    "MobileNet with an MLP": "network, mlp",
    "MobileNet with a random forest": "network, forest",
    "Descriptors with an SVM": "descriptors",
    "Descriptors with an MLP": "descriptors, mlp",
    "Descriptors with a random forest": "descriptors, forest",
    "Eight border pixels with a random forest": "border pixels",
}


def comparison(evaluation):
    """The rows of the table that compares all classifiers."""
    for title, name in MODELS.items():
        model, web = evaluation["models"][name], evaluation["field"].get(name)
        cells = [model["color"]["accuracy"], model.get("swapped_test", {}).get("accuracy")]
        cells += [model["color"]["healthy_recall"], web and web["accuracy"]]
        yield " | ".join([f"| {title}", *(interval(c) if c else "not measured" for c in cells)]) + " |"


@pytest.fixture(scope="module")
def results():
    names = ("evaluation", "features", "release", "benchmark", "kubernetes")
    return {name: json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8")) for name in names}


def test_readme(results):
    readme, evaluation = page("README.md"), results["evaluation"]
    models, monitor = evaluation["models"], evaluation["monitor"]
    served, originals = models["network, all versions"], models["network, color only"]
    field = evaluation["field"]["network, all versions"]["accuracy"]
    simulation = results["release"]["simulation"]
    at_20 = simulation["loss_of_healthy_recall"].index(0.2)
    checks = results["release"]["cross_validation"]
    largest = max(r["memory_mb"] for r in results["benchmark"]["largest accepted"])
    quoted = [
        f"right for {percent(served['color']['accuracy']['value'])}% of photographs "
        f"(95% interval {span(served['color']['accuracy'])})",
        f"right for {percent(field['value'])}% ({span(field)})",
        f"marks {percent(monitor['flagged']['field'])}% of the web photographs",
        f"only {percent(monitor['flagged']['color'])}% of new leaves",
        f"model scores {percent(models['network, leaves mixed']['color']['accuracy']['value'])}%",
        f"held out it scores {percent(evaluation['unseen_stretches']['accuracy']['value'])}%",
        f"right for {percent(models['border pixels']['color']['accuracy']['value'])}% of the photographs",
        f"falls from {percent(originals['color']['accuracy']['value'])}% to "
        f"{percent(originals['swapped_test']['accuracy']['value'])}%",
        f"{percent(checks['accuracy']['errors'])}% and {percent(checks['recall, healthy']['errors'])}% of them",
        f"accepts below {-(-largest // 50) * 50:,.0f} MB",
        *comparison(evaluation),
        f"lets through {100 * simulation['released_despite_loss_plain'][at_20]:.0f}% of the models",
        f"after a median of {monitor['changes']['field']['median']:.0f}, and a stream with a quarter of them "
        f"after {monitor['changes']['field, 25%']['median']:.0f}",
        f"about {results['benchmark']['256 pixels'][1]['answers_per_second']:.0f} of them per second",
        f"lost {results['kubernetes']['killed pod']['failed']} of",
        f"raised the alert {results['kubernetes']['monitoring']['seconds_until_the_alert']} seconds after them",
    ]
    for sentence in quoted:
        assert sentence in readme, sentence
    assert simulation["released_despite_loss"][at_20] == 0
    planned = ("no change", "new model", "damaged model", "rollback")
    assert not any(results["kubernetes"][step]["failed"] for step in planned)
    assert results["kubernetes"]["web_app"]["counted_and_recorded_by_the_service"]


def test_model_card_and_report(results):
    models = results["evaluation"]["models"]
    names = ("network, all versions", "network, color only", "descriptors")
    card, report = page("docs/model_card.md"), page("docs/report.md")
    for condition in ("color", "swapped_test", "rotated", "darker", "blurred"):
        served = models["network, all versions"][condition]
        keys = ("accuracy", "early_blight_recall", "late_blight_recall", "healthy_recall")
        assert " | ".join(interval(served[k]) for k in keys) in card
        assert " | ".join(interval(models[n][condition]["accuracy"]) for n in names) in report
    simulation = results["release"]["simulation"]
    at_limit = simulation["loss_of_healthy_recall"].index(load_params()["release"]["loss"]["recall, healthy"])
    assert f"released in {percent(simulation['released_despite_loss'][at_limit])}% of the cases" in report
    for row in comparison(results["evaluation"]):
        assert row in report
    monitor = results["evaluation"]["monitor"]
    for name in ("field", "swapped_test", "blurred", "field, 25%"):
        assert re.search(rf"(after|of) {monitor['changes'][name]['median']:.0f}\b", report), name


def test_statistics_and_rules(results):
    text, checks = page("docs/statistics.md"), results["release"]["cross_validation"]
    for name in ("accuracy", "recall, healthy"):
        c = checks[name]
        cells = (
            percent(c["loss"]),
            f"{percent(c['errors'])}% of {checks['data_sets']}",
            f"{percent(c['errors_at_most'])}%",
        )
        assert " | ".join(cells) in text
        assert c["errors_at_most"] < checks["level"]
    rules = load_params()["release"]
    assert [evidence_needed(rules, k) for k in (1, 2, 3)] == pytest.approx([40, 120, 240])
    assert "40, then 120, then 240" in text
    limits = page("docs/promotion.md")
    assert (
        f"less than 3 points for the blights, {100 * rules['loss']['recall, healthy']:.0f} for healthy leaves" in limits
    )
    assert f"smallest value is $`b_1 = {simultaneous_bounds(269, 0.95)[0]:.3f}`$, against $`p = {1 / 270:.3f}`$" in text


def test_features_page(results):
    text = page("docs/features.md")
    for entry in results["features"]["accuracy"].values():
        assert interval(entry) in text or f"{percent(entry['value'])}%" in text


def test_every_link_inside_the_repository_works():
    for path in [ROOT / "README.md", *(ROOT / "docs").glob("*.md")]:
        for target in re.findall(r"\]\((?!https?://)([^)#]+)", path.read_text(encoding="utf-8")):
            assert (path.parent / target).exists(), f"{path.name} links to {target}"
