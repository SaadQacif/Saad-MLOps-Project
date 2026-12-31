"""The results quoted in the README and in docs/ are the ones in results/."""

import json
import re

import pytest

from potato_leaf.config import RESULTS, ROOT


def percent(value):
    return f"{100 * value + 1e-9:.1f}"


def span(entry):
    return f"{percent(entry['low'])} to {percent(entry['high'])}"


def interval(entry):
    return f"{percent(entry['value'])} ({span(entry)})"


def page(name):
    return (ROOT / name).read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def results():
    names = ("evaluation", "features", "release", "benchmark", "kubernetes")
    return {name: json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8")) for name in names}


def test_readme(results):
    readme, evaluation = page("README.md"), results["evaluation"]
    models, monitor = evaluation["models"], evaluation["monitor"]
    served, originals = models["network, all versions"], models["network, color only"]
    rows = {
        "Network, trained on four versions (served)": served,
        "Network, trained on original photographs only": originals,
        "Measured descriptors and a support vector machine": models["descriptors"],
    }
    quoted = [
        f"| {title} | {interval(m['color']['accuracy'])} | {interval(m['swapped_test']['accuracy'])} "
        f"| {interval(m['color']['healthy_recall'])} |"
        for title, m in rows.items()
    ]
    field = evaluation["field"]["network, all versions"]["accuracy"]
    border = models["border pixels"]["color"]
    simulation = results["release"]["simulation"]
    at_20 = simulation["loss_of_healthy_recall"].index(0.2)
    quoted += [
        f"right for {percent(served['color']['accuracy']['value'])}% of photographs "
        f"(95% interval {span(served['color']['accuracy'])})",
        f"right for {percent(field['value'])}% ({span(field)})",
        f"marks {percent(monitor['flagged']['field'])}% of the web photographs",
        f"only {percent(monitor['flagged']['color'])}% of new leaves",
        f"model scores {percent(models['network, leaves mixed']['color']['accuracy']['value'])}%",
        f"held out it scores {percent(evaluation['unseen_stretches']['accuracy']['value'])}%",
        f"right for {percent(border['accuracy']['value'])}% of the photographs",
        f"| {interval(border['accuracy'])} | not measured | {interval(border['healthy_recall'])} |",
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
    at_12 = simulation["loss_of_healthy_recall"].index(0.12)
    assert f"released in {percent(simulation['released_despite_loss'][at_12])}% of the cases" in report
    monitor = results["evaluation"]["monitor"]
    for name in ("field", "swapped_test", "blurred", "field, 25%", "darker"):
        assert re.search(rf"(after|of) {monitor['changes'][name]['median']:.0f}\b", report), name


def test_features_page(results):
    text = page("docs/features.md")
    for entry in results["features"]["accuracy"].values():
        assert interval(entry) in text or f"{percent(entry['value'])}%" in text


def test_every_link_inside_the_repository_works():
    for path in [ROOT / "README.md", *(ROOT / "docs").glob("*.md")]:
        for target in re.findall(r"\]\((?!https?://)([^)#]+)", path.read_text(encoding="utf-8")):
            assert (path.parent / target).exists(), f"{path.name} links to {target}"
