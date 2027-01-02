"""The results quoted in the README and in docs/ are the ones in results/."""

import hashlib
import json
import re
import tomllib

import compare_results
import pytest
import yaml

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
    "MobileNetV3, linear (served)": "network, all versions",
    "MobileNetV3, SVM": "network, svm",
    "MobileNetV3, MLP": "network, mlp",
    "MobileNetV3, random forest": "network, forest",
    "Descriptors, SVM": "descriptors",
    "Descriptors, MLP": "descriptors, mlp",
    "Descriptors, random forest": "descriptors, forest",
    "Eight border pixels, random forest": "border pixels",
}


def comparison(evaluation):
    """The rows of the table that compares all classifiers."""
    for title, name in MODELS.items():
        model, web = evaluation["models"][name], evaluation["field"].get(name)
        cells = [model["color"]["accuracy"], model.get("swapped_test", {}).get("accuracy")]
        cells += [model["color"]["healthy_recall"], web and web["accuracy"]]
        yield " | ".join([f"| {title}", *(interval(c) if c else "not evaluated" for c in cells)]) + " |"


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
        f"accuracy of the served model is {percent(served['color']['accuracy']['value'])}% "
        f"(95% confidence interval {span(served['color']['accuracy'])})",
        f"collected from the web, it is {percent(field['value'])}% ({span(field)})",
        f"rejects {percent(monitor['flagged']['field'])}% of the PlantDoc images and "
        f"{percent(monitor['flagged']['color'])}% of the images of held-out PlantVillage leaves",
        f"estimated accuracy to {percent(models['network, leaves mixed']['color']['accuracy']['value'])}%",
        f"acquisition sequence reduces it to {percent(evaluation['unseen_stretches']['accuracy']['value'])}%",
        f"attains an accuracy of {percent(models['border pixels']['color']['accuracy']['value'])}%",
        f"decreases from {percent(originals['color']['accuracy']['value'])}% to "
        f"{percent(originals['swapped_test']['accuracy']['value'])}%",
        f"{percent(checks['accuracy']['errors'])}% and {percent(checks['recall, healthy']['errors'])}% of the data",
        f"below {-(-largest // 50) * 50:,.0f} MB for the most expensive inputs",
        *comparison(evaluation),
        f"accepts {100 * simulation['released_despite_loss_plain'][at_20]:.0f}% of the candidates",
        f"after a median of {monitor['changes']['field']['median']:.0f} images on streams of PlantDoc images, "
        f"and after a median of {monitor['changes']['field, 25%']['median']:.0f} images",
        f"throughput is {results['benchmark']['256 pixels'][1]['answers_per_second']:.0f} images per second",
        f"caused {results['kubernetes']['killed pod']['failed']} failures in",
        f"alert was raised {results['kubernetes']['monitoring']['seconds_until_the_alert']} seconds after",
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
    assert f"promoted in {percent(simulation['released_despite_loss'][at_limit])}% of the runs" in report
    for row in comparison(results["evaluation"]):
        assert row in report
    monitor = results["evaluation"]["monitor"]
    delays = {"field": "PlantDoc", "swapped_test": "replaced", "blurred": "blurred", "field, 25%": "a stream"}
    for name, change in delays.items():
        assert re.search(rf"\b{monitor['changes'][name]['median']:.0f} (images )?for {change}", report), name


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
    assert [evidence_needed(rules, k) for k in (1, 2, 3)] == pytest.approx([40, 120, 480])
    assert "40, then 120, then 480" in text
    margin = f"{100 * rules['loss']['recall, healthy']:.0f} for healthy leaves"
    assert f"less than 3 percentage points for the blights, {margin}" in page("docs/promotion.md")
    assert f"smallest value is $`b_1 = {simultaneous_bounds(269, 0.95)[0]:.3f}`$, against $`p = {1 / 270:.3f}`$" in text


def test_features_page(results):
    text = page("docs/features.md")
    for entry in results["features"]["accuracy"].values():
        assert interval(entry) in text or f"{percent(entry['value'])}%" in text


def test_every_link_inside_the_repository_works():
    for path in [ROOT / "README.md", *(ROOT / "docs").glob("*.md")]:
        for target in re.findall(r"\]\((?!https?://)([^)#]+)", path.read_text(encoding="utf-8")):
            assert (path.parent / target).exists(), f"{path.name} links to {target}"


def test_the_alert_tests_expect_the_texts_of_the_alerts():
    """promtool runs only on GitHub. This finds a changed text before that."""
    rules = yaml.safe_load((ROOT / "monitoring/alerts.yaml").read_text(encoding="utf-8"))
    tests = yaml.safe_load((ROOT / "monitoring/alerts_test.yaml").read_text(encoding="utf-8"))
    texts = {r["alert"]: r["annotations"]["summary"] for g in rules["groups"] for r in g["rules"] if "alert" in r}
    for case in (c for t in tests["tests"] for c in t.get("alert_rule_test", [])):
        for expected in case.get("exp_alerts") or []:
            text = texts[case["alertname"]]
            for name, value in (expected.get("exp_labels") or {}).items():
                text = text.replace("{{ $labels." + name + " }}", value)
            assert expected["exp_annotations"]["summary"] == text


def test_the_formulas_use_only_macros_that_github_displays():
    for path in [ROOT / "README.md", *(ROOT / "docs").rglob("*.md")]:
        text = path.read_text(encoding="utf-8")
        assert "\\operatorname" not in text, f"{path.name}: GitHub refuses this macro, and \\mathrm replaces it"


def test_every_statement_of_the_licence_names_the_same_one():
    """The code is under the Apache License 2.0, and the model keeps the licence of the photographs."""
    text = (ROOT / "LICENSE").read_bytes()  # the text that the Apache Software Foundation publishes, without a change
    assert hashlib.sha256(text).hexdigest() == "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"
    assert "Copyright 2025-2027 Saad Qacif" in (ROOT / "NOTICE").read_text(encoding="utf-8")
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert (project["license"], project["license-files"]) == ("Apache-2.0", ["LICENSE", "NOTICE"])
    for file in ("README.md", "NOTICE", "docs/model_card.md", "web/index.html", ".github/release.py"):
        words = (ROOT / file).read_text(encoding="utf-8")
        assert re.search(r"Apache License,?( Version)? 2\.0", words) and "CC BY-SA 3.0" in words, file
    labels = re.findall(r'image\.licenses="?([^"\n]+)', (ROOT / "Dockerfile").read_text(encoding="utf-8"))
    assert labels == ["Apache-2.0", "Apache-2.0 AND CC-BY-SA-3.0"]


def test_flattened_probabilities_are_found_in_the_results_of_the_pipeline(results, tmp_path, monkeypatch, capsys):
    """With p' = 0.01 p + 0.99 / 3 every class stays the same, and the calibration error rises to about 0.64."""
    for name in ("evaluation", "features", "release"):
        (tmp_path / f"{name}.json").write_text(json.dumps(results[name]))
    monkeypatch.setattr(compare_results, "RESULTS", tmp_path)
    monkeypatch.setattr(compare_results, "committed", lambda name: results[name])
    compare_results.main()
    altered = results["evaluation"] | {"calibration_error": results["evaluation"]["calibration_error"] + 0.002}
    (tmp_path / "evaluation.json").write_text(json.dumps(altered))
    with pytest.raises(SystemExit, match="1 of"):
        compare_results.main()
    assert "evaluation/calibration_error" in capsys.readouterr().out
