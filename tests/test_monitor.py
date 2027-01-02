"""The monitor's verdicts, and above all when it has to say that it has none."""

import json

import numpy as np
import pytest

from potato_leaf.monitor import main

GOOD = {
    "id": "x",
    "label": "healthy",
    "familiarity": 0.5,
    "familiar": True,
    "answered": True,
    "familiarity_bound": 0.6,
    "model": "a",
}


@pytest.fixture
def write(tmp_path):
    def make(p_values, model="a", labels=None, start=0):
        with open(tmp_path / "log.jsonl", "a", encoding="utf-8") as f:
            for i, p in enumerate(p_values, start):
                record = GOOD | {"id": str(i), "familiarity": p, "familiar": p >= 0.01, "model": model}
                record["answered"] = record["familiar"]
                record["familiarity_bound"] = p
                f.write(json.dumps(record) + "\n")
        if labels:
            text = "id,label\n" + "".join(f"{i},{label}\n" for i, label in enumerate(labels))
            (tmp_path / "labels.csv").write_text(text, encoding="utf-8")

    return make


@pytest.fixture
def run(tmp_path, capsys):
    def call(labels=False):
        code = main(["--log", str(tmp_path / "log.jsonl"), *(["--labels", str(tmp_path / "labels.csv")] * labels)])
        return code, json.loads(capsys.readouterr().out)

    return call


def test_too_few_predictions_are_not_called_unchanged(write, run):
    write([0.5] * 5)
    code, report = run()
    assert (code, report["photographs"]["status"]) == (3, "too few predictions")


def test_unchanged_and_changed_photographs(write, run):
    write(np.random.default_rng(0).uniform(size=300).tolist())
    code, report = run()
    assert (code, report["photographs"]["status"]) == (0, "no change found")
    write([0.001] * 6, start=300)
    code, report = run()
    assert (code, report["photographs"]["status"]) == (1, "changed")
    assert 300 < report["photographs"]["first_alarm_after"] <= 306
    # a new model has its own idea of a familiar photograph, so its predictions are judged alone
    write([0.5] * 40, model="b", start=306)
    code, report = run()
    assert (code, report["photographs"]["predictions"]) == (0, 40)


@pytest.mark.parametrize(
    "line",
    ["not json", "[]", "null", "{}"]
    + [json.dumps({k: v for k, v in GOOD.items() if k != missing}) for missing in GOOD]
    + [json.dumps(GOOD | {"id": "0"}), json.dumps(GOOD | {"id": 7}), json.dumps(GOOD | {"label": "tomato"})]
    + [json.dumps(GOOD | {"label": ["healthy"]}), json.dumps(GOOD | {"familiar": "yes"})]
    + [json.dumps(GOOD | {"answered": 1})]
    + [json.dumps(GOOD | {n: p}) for n in ("familiarity", "familiarity_bound") for p in (0, 1.2, "high", None, True)],
)
def test_a_log_of_another_form_gives_no_verdict(write, run, tmp_path, line):
    write([0.5] * 40)
    with open(tmp_path / "log.jsonl", "a") as f:
        f.write(line + "\n")
    code, report = run()
    assert code == 2
    assert "Line 41" in report["log"]["reason"]


def test_a_missing_log_gives_no_verdict(run):
    assert run()[0] == 2


def test_the_accuracy_refers_to_the_diagnoses_that_were_given(write, run):
    """Errors on photographs without a diagnosis reached nobody. They are counted and not judged."""
    write([0.5] * 60 + [0.005] * 40, labels=["healthy"] * 60 + ["late_blight"] * 40)
    _, report = run(labels=True)
    assert report["accuracy"]["status"] == "no change found" and report["accuracy"]["accuracy"] == 1
    assert (report["accuracy"]["labelled"], report["accuracy"]["withheld"]) == (60, 40)
    assert report["photographs"]["withheld"] == 40 and report["photographs"]["answers"] == {"healthy": 60}


def test_accuracy_from_labels(write, run, tmp_path):
    write([0.5] * 100, labels=["healthy"] * 97 + ["late_blight"] * 3)
    code, report = run(labels=True)
    assert code == 0
    assert report["accuracy"]["accuracy"] == 0.97
    low, high = report["accuracy"]["interval"]
    assert low < 0.97 < high
    write([], labels=["healthy"] * 80 + ["late_blight"] * 20)
    code, report = run(labels=True)
    assert (code, report["accuracy"]["status"]) == (1, "changed")
    write([], labels=["healthy"] * 10)
    code, report = run(labels=True)
    assert (code, report["accuracy"]["status"]) == (3, "too few predictions")
    for bad in ("id,label\n999,healthy\n", "id,label\n1,tomato\n", "id,label\n1,healthy\n1,healthy\n", "a,b\n1,2\n"):
        (tmp_path / "labels.csv").write_text(bad)
        assert run(labels=True)[0] == 2
