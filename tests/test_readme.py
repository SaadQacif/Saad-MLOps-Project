"""Every result quoted in the README is the one in results/evaluation.json."""

import json

import pytest

from potato_leaf.config import RESULTS, ROOT


def percent(value):
    return f"{100 * value + 1e-9:.1f}"


def interval(entry):
    return f"{percent(entry['value'])} ({percent(entry['low'])} to {percent(entry['high'])})"


@pytest.fixture(scope="module")
def pages():
    results = json.loads((RESULTS / "evaluation.json").read_text(encoding="utf-8"))
    return (ROOT / "README.md").read_text(encoding="utf-8"), results


def test_table(pages):
    readme, results = pages
    rows = {
        "Network, trained on four versions (released)": "network, all versions",
        "Network, trained on original photographs only": "network, color only",
        "30 measured leaf descriptors and a support vector machine": "descriptors",
        "Eight border pixels and a random forest": "border pixels",
    }
    for title, name in rows.items():
        r = results["models"][name]["color"]
        assert f"| {title} | {interval(r['accuracy'])} | {interval(r['healthy_recall'])} |" in readme


def test_sentences(pages):
    readme, results = pages
    models, field, monitor = results["models"], results["field"]["network, all versions"], results["monitor"]
    released, original = models["network, all versions"], models["network, color only"]

    def span(entry):
        return f"{percent(entry['low'])} to {percent(entry['high'])}"

    accuracy, mixed = released["color"]["accuracy"], models["network, leaves mixed"]["color"]["accuracy"]
    quoted = [
        f"right for {percent(accuracy['value'])}% of photographs (95% interval {span(accuracy)})",
        f"right for {percent(field['accuracy']['value'])}% ({span(field['accuracy'])})",
        f"marks {percent(monitor['flagged']['field'])}% of those web photographs",
        f"only {percent(monitor['flagged']['color'])}% of new leaves",
        f"scores {percent(mixed['value'])}%, which is {percent(mixed['value'] - accuracy['value'])} points too high",
        f"right for {percent(models['border pixels']['color']['accuracy']['value'])}% of them",
        f"from {percent(original['color']['accuracy']['value'])}% to "
        f"{percent(original['swapped_test']['accuracy']['value'])}%",
        f"keeps {percent(released['swapped_test']['accuracy']['value'])}% on backgrounds",
        f"false alarm in {percent(monitor['alarms']['color'])}% of windows",
        f"{percent(monitor['alarms']['field_quarter'])}% of the windows in which only a quarter",
    ]
    for sentence in quoted:
        assert sentence in readme, sentence
    assert all(monitor["alarms"][name] == 1 for name in ("field", "blurred", "swapped_test"))
