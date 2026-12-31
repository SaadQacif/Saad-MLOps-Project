"""The committed results of the study follow from the stored probabilities, and its documents quote them."""

import json
import re

import numpy as np
import pytest

from potato_leaf.config import ROOT
from potato_leaf.shift import summarise, tables
from potato_leaf.shift.collect import targets

DOCUMENTS = ROOT / "docs/research"
STUDIED = pytest.mark.skipif(not (summarise.RESULTS / "matrix.json").exists(), reason="the study has not run yet")
AUDITED = pytest.mark.skipif(not (summarise.RESULTS / "collections.json").exists(), reason="not counted yet")


@pytest.fixture(scope="module")
def results():
    return tables.load()


def same(a, b, where=""):
    """Equal up to rounding in the last digits, which may differ between processors."""
    if isinstance(a, dict):
        assert a.keys() == b.keys(), where
        for key in a:
            same(a[key], b[key], f"{where}/{key}")
    elif isinstance(a, list):
        assert len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            same(x, y, f"{where}/{i}")
    elif isinstance(a, float) or isinstance(b, float):
        assert a == pytest.approx(b, rel=1e-6, abs=1e-6), where
    else:
        assert a == b, where


@STUDIED
def test_the_results_follow_from_the_stored_probabilities(tmp_path, monkeypatch, results):
    monkeypatch.setattr(summarise, "RESULTS", tmp_path)
    summarise.main()
    for path in sorted(tmp_path.glob("*.json")):
        same(json.loads(path.read_text(encoding="utf-8")), results[path.stem], path.stem)


@STUDIED
def test_the_report_quotes_the_tables(results):
    report = (DOCUMENTS / "report.md").read_text(encoding="utf-8")
    for name, text in tables.everything(results).items():
        assert text in report, f"The report does not hold the current table `{name}`."


def test_the_protocol_describes_the_manifest():
    protocol, table = (DOCUMENTS / "protocol.md").read_text(encoding="utf-8"), targets()
    names = ("adaptation", "selection", "calibration", "test", "replication")
    for name in names:
        part = table[table.partition == name]
        groups = part.groupby("label").group.nunique()[["early_blight", "late_blight", "healthy"]]
        row = next(line for line in protocol.splitlines() if line.startswith(f"| {name.capitalize()} |"))
        assert " / ".join(map(str, groups)) in row
        assert str(int(len(part) / 3)) in row


@AUDITED
def test_the_audit_quotes_its_counts(results):
    audit = (DOCUMENTS / "audit.md").read_text(encoding="utf-8")
    first, second = results["collections"]["tanzania-2023"], results["collections"]["tanzania-2025"]
    numbers = [
        sum(first["readable"].values()) + first["unreadable"],
        sum(first["readable"].values()),
        sum(first["identical_to_another_file"].values()),
        sum(first["distinct_contents"].values()),
        *first["distinct_contents"].values(),
        first["near_duplicate_pairs"],
        *first["groups"].values(),
        sum(second["files"].values()),
    ]
    for number in numbers:
        assert f"{number:,}" in audit, number


def test_every_class_agrees_with_the_names_of_the_archive_and_of_the_file():
    names = {"early_blight": "EARLYBLT", "late_blight": "LATEBLT", "healthy": "HEALTHY"}
    for row in targets().itertuples():
        assert row.archive.upper().startswith(names[row.label]) and row.file.upper().startswith(names[row.label])


def test_no_partition_shares_a_photograph_or_a_group():
    table = targets()
    assert table.sha256.is_unique
    assert (table.groupby(["collection", "group"]).partition.nunique() == 1).all()
    days = table[table.collection == "tanzania-2023"].groupby(["label", "partition"]).day.agg(set).unstack()
    for _, row in days.iterrows():
        assert not row["adaptation"] & (row["selection"] | row["calibration"] | row["test"])


@STUDIED
def test_stored_probabilities_are_distributions():
    with np.load(summarise.PARTS / "mobilenet.npz") as arrays:
        p = arrays["mobilenet/all/none/linear/target"]
    left_out = np.isnan(p).any(axis=1)
    assert left_out.sum() == 900, "the photographs of the adaptation partition"
    np.testing.assert_allclose(p[~left_out].sum(axis=1), 1, atol=1e-5)


def test_formulas_of_the_documents_are_in_the_form_that_github_renders():
    for path in DOCUMENTS.glob("*.md"):
        text = path.read_text(encoding="utf-8")
        assert text.count("```") % 2 == 0, path.name
        outside = re.sub(r"```.*?```", "", text, flags=re.S)
        assert not re.search(r"(?<!`)\$(?!`)", re.sub(r"\$`[^`]*`\$", "", outside)), path.name
        assert not re.search(r"[\u2013\u2014]", text), path.name


@STUDIED
def test_mlflow_receives_every_cell_once(tmp_path, monkeypatch, results):
    mlflow = pytest.importorskip("mlflow")
    from potato_leaf.shift import track

    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'runs.db').as_posix()}")
    before = mlflow.get_tracking_uri()
    try:
        mlflow.set_tracking_uri(f"sqlite:///{(tmp_path / 'runs.db').as_posix()}")
        track.main()
        track.main()
        runs = mlflow.search_runs(experiment_names=[track.NAME], output_format="list")
    finally:
        mlflow.set_tracking_uri(before)
    assert sorted(r.data.tags["cell"] for r in runs) == sorted(results["matrix"])
    for run in runs:
        measured = results["matrix"][run.data.tags["cell"]]["test"]["balanced_accuracy"]
        assert run.data.metrics["test.balanced_accuracy"] == measured


@STUDIED
def test_the_other_documents_quote_the_study(results):
    matrix, source, served = results["matrix"], results["source"], results["focus"]["baseline"]
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for cell in (served, results["focus"]["final"], "dinov2/all/none/linear", "dinov2/all/mean/linear"):
        values = [source[cell]["color"], *(matrix[cell][n]["interval"] for n in tables.COLLECTIONS)]
        assert " | ".join(tables.interval(v) for v in values) in readme, cell
    tested = results["hypotheses"]
    first, second = (abs(100 * tested[n]["H1 representation"]["difference"]) for n in tables.COLLECTIONS)
    assert f"by {first:.1f} and {second:.1f} percentage points" in readme
    limit = next(c for c in results["selective"][served]["certified"] if c["risk"] == 0.2)
    for name in tables.COLLECTIONS:
        assert f"{tables.percent(limit[name]['risk'])}%" in readme
        assert f"{tables.percent(results['novelty']['mobilenet'][name]['0.01'])}%" in readme
        row = [tables.interval(matrix[served][name]["interval"]), *map(tables.percent, matrix[served][name]["recall"])]
        assert " | ".join(row) in (ROOT / "docs/model_card.md").read_text(encoding="utf-8")
        assert tables.percent(matrix[served][name]["interval"]["value"]) in (ROOT / "docs/report.md").read_text("utf-8")


@STUDIED
def test_the_baseline_and_the_study_describe_the_same_model(results):
    """The study computes the features and the classifier again, and both agree with the results of the pipeline."""
    evaluation = json.loads((ROOT / "results/evaluation.json").read_text(encoding="utf-8"))
    served = results["matrix"][results["focus"]["baseline"]]["plantdoc"]["accuracy"]
    assert served == pytest.approx(evaluation["field"]["network, all versions"]["accuracy"]["value"], abs=1e-4)
    rejected = results["novelty"]["mobilenet"]["plantdoc"]["0.01"]
    assert rejected == pytest.approx(evaluation["monitor"]["flagged"]["field"], abs=0.02)
