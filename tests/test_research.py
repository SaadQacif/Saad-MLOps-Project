"""The committed results of the study follow from the stored probabilities, and its documents quote them."""

import json
import re
import shutil

import compare_study
import numpy as np
import pytest

from potato_leaf.bets import evidence_of_gain
from potato_leaf.config import ROOT
from potato_leaf.shift import summarise, tables
from potato_leaf.shift.collect import targets
from potato_leaf.shift.selective import evidence_of_risk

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


def test_the_report_quotes_the_comparison_of_two_executions():
    report = (DOCUMENTS / "report.md").read_text(encoding="utf-8")
    files = {"Version 1.5": "comparison_with_version_1.5.json", "Second execution": "reproduction.json"}
    records = {k: json.loads((ROOT / "research" / file).read_text(encoding="utf-8")) for k, file in files.items()}
    for record in records.values():
        assert record["excessive"] == 0
        assert set(record["differences"]) == {*tables.QUANTITIES, "text array"}
        assert all(kind["largest"] <= kind["limit"] for kind in record["differences"].values())
        assert f"/actions/runs/{record['run']})" in report and f"`{record['commit'][:12]}`" in report
    assert tables.reproduction(records) in report


def test_the_report_quotes_the_measured_times(results):
    """The sentences of Section 8.8 round the values of its table."""
    report = (DOCUMENTS / "report.md").read_text(encoding="utf-8")
    cost = {role: bundle["cost"] for role, bundle in results["deployment"]["bundles"].items()}
    served, large = cost["baseline"], cost["chosen on PlantVillage"]
    parts = served["parts_ms"]
    rest = parts["served classifier"] + parts["other classifiers"] + parts["novelty test"]
    for sentence in (
        f"the median time of an answer is {served['latency_ms']:.0f} ms",
        f"require {parts['decoding'] + parts['preparation']:.0f} ms of it and the network {parts['network']:.0f} ms",
        f"the novelty test together require {rest:.0f} ms",
        f"For DINOv2 the median time is {large['latency_ms']:.0f} ms, of which the network requires "
        f"{large['parts_ms']['network']:.0f} ms",
        f"The processor of this measurement is an {served['machine']['processor']}.",
    ):
        assert sentence in report, sentence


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
def test_mlflow_receives_every_cell_once(store, results):
    from potato_leaf.shift import track

    track.main()
    track.main()
    runs = store.search_runs(experiment_names=[track.NAME], output_format="list")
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
        policy = results["operation"][served]["policies"]
        assert f"{tables.percent(policy['novelty, field'][name]['coverage']['value'])}%" in readme
        row = [tables.interval(matrix[served][name]["interval"]), *map(tables.percent, matrix[served][name]["recall"])]
        assert " | ".join(row) in (ROOT / "docs/model_card.md").read_text(encoding="utf-8")
        assert tables.percent(matrix[served][name]["interval"]["value"]) in (ROOT / "docs/report.md").read_text("utf-8")
    both = results["operation"][served]["policies"]["novelty, field, and threshold"]["replication"]
    risk, coverage = (tables.percent(both[k]["value"]) for k in ("risk", "coverage"))
    assert f"the risk on the second collection is {risk}% for the {coverage}% of its photographs" in readme


@STUDIED
def test_the_documents_quote_the_analysis_by_day(results):
    """The sentences about days in the report, the README, the model card and the theory."""
    found, served = results["days"], results["focus"]["baseline"]
    percent, entry = tables.percent, found["methods"][served]
    report, readme, card, theory, criteria = (
        (ROOT / name).read_text(encoding="utf-8")
        for name in ("docs/research/report.md", "README.md", "docs/model_card.md", "docs/research/theory.md")
        + ("docs/research/promotion.md",)
    )
    late = [v["value"] for v in entry["by class and day"]["1"].values()]
    assert f"late blight is {percent(min(late))}% on one day and {percent(max(late))}% on another" in readme
    assert f"{percent(min(late))}% of the photographs of 27 January and in {percent(max(late))}%" in report
    assert f"by up to {100 * (max(late) - min(late)):.0f} percentage points" in report
    units = entry["days as units"]
    assert all(f"{percent(units['low'])}% to {percent(units['high'])}%" in text for text in (readme, card))
    ratios = [[v["ratio of the standard errors"] for v in found[k].values()] for k in ("methods", "comparisons")]
    assert f"larger by a factor between {min(ratios[0]):.1f} and {max(ratios[0]):.1f}" in report
    assert f"the factor lies between {min(ratios[1]):.1f} and {max(ratios[1]):.1f}" in report
    assert max(v["homogeneity of the days"] for v in found["methods"].values()) <= 0.002
    exchanged = [
        found["comparisons"][k]["exchange of days"]["p"] for k in ("H3 covariance alignment", "H1 representation")
    ]
    assert f"with a p-value of {exchanged[0]:.3f}. The inferiority" in report
    assert f"in this test, with a p-value of {exchanged[1]:.3f}." in report
    final = found["methods"][results["focus"]["final"]]["without each day"]
    gains = [100 * (final[day] - value) for day, value in entry["without each day"].items()]
    assert f"lies between {min(gains):+.1f} and {max(gains):+.1f} points whichever day is removed" in report
    needed, smallest = found["days needed"], found["smallest limit"]
    assert "at least {}, {} or {} days without".format(*needed.values()) in theory
    assert (
        "{:.0f}% for three days, {:.0f}% for six and {:.0f}% for nine".format(*(100 * v for v in smallest.values()))
        in theory
    )
    assert f"at least {needed['0.1']} days without a single error" in criteria
    for limit, groups in ((0.05, "132"), (0.1, "64"), (0.2, "30")):
        enough = [evidence_of_gain(np.full(int(groups) - k, 3 * limit / 5), 1 - limit) >= 20 for k in (0, 1)]
        assert enough == [True, False] and groups in theory


@STUDIED
def test_the_documents_quote_the_analysis_of_the_groups(results):
    """The sentences about shared plants, about the risk of each class and about neighbouring groups."""
    report, audit, theory = (
        (DOCUMENTS / f"{name}.md").read_text(encoding="utf-8") for name in ("report", "audit", "theory")
    )
    stored, focus = summarise.Stored(), results["focus"]
    cells = {cell.name: cell for cell in summarise.matrix()}
    rows, known = stored.rows("calibration"), stored.set("calibration")
    shown = []
    for cell in (cells[focus["final"]], cells[focus["chosen on PlantVillage"]]):
        p = stored.p(cell, "calibration")
        strictest = max(summarise.thresholds(stored.p(cell, "selection").max(axis=1)))
        correct = summarise.right(p, stored.classes[rows])
        found = [evidence_of_risk(correct, p.max(axis=1), known["groups"], strictest, 0.2, 5, n) for n in (1, 2)]
        assert found[0] >= 20 > found[1]
        shown.append(found)
    assert "is {:.1f} for the final method and {:.1f} for the method".format(*(s[1] for s in shown)) in report
    assert f"is {shown[0][0]:.1f} if all groups are independent and {shown[0][1]:.1f} if pairs" in theory

    entry = results["operation"][focus["final"]]["sums over groups"]["test"]
    assert f"is at most {tables.percent(max(entry['risk_by_class']))}% for every class" in report
    cell = cells[focus["chosen on PlantVillage"]]
    entry, p = results["operation"][cell.name]["sums over groups"], stored.p(cell, "test")
    healthy = stored.classes[stored.rows("test")] == 2
    answers = healthy & (p.max(axis=1) >= entry["threshold"])
    assert answers.sum() == 31 and (p.argmax(axis=1)[answers] != 2).all()
    for text in (report, theory):
        assert f"risk for all classes is {tables.percent(entry['test']['risk']['value'])}%" in text or (
            f"risk over all classes is {tables.percent(entry['test']['risk']['value'])}%" in text
        )

    near = results["neighbours"]["test groups with a neighbour in another partition"]
    for text in (report, audit):
        assert f"{tables.percent(near['30'])}% have a group of the same class within 30 seconds" in text
        assert f"{tables.percent(near['60'])}% within 60 seconds" in text
    assert f"{tables.percent(near['300'])}% within five minutes" in audit
    longer = results["pauses"]
    assert max(longer["30"]["evidence"].values()) < 5 and longer["30"]["calibration groups"] == 100
    assert longer["30"]["most photographs of a group"] == 15 and longer["10"]["calibration groups"] == 115
    adjusted = {k: [h["p_holm"] < 0.05 for h in v["test"]["hypotheses"].values()] for k, v in longer.items()}
    assert all(v[2] and not v[1] for v in adjusted.values())
    assert [v[0] for v in adjusted.values()] == [True] * 5 + [False]


@STUDIED
def test_the_baseline_and_the_study_describe_the_same_model(results):
    """The study computes the features and the classifier again, and both agree with the results of the pipeline."""
    evaluation = json.loads((ROOT / "results/evaluation.json").read_text(encoding="utf-8"))
    served = results["matrix"][results["focus"]["baseline"]]["plantdoc"]["accuracy"]
    assert served == pytest.approx(evaluation["field"]["network, all versions"]["accuracy"]["value"], abs=1e-4)
    rejected = results["novelty"]["mobilenet"]["plantdoc"]["0.01"]
    assert rejected == pytest.approx(evaluation["monitor"]["flagged"]["field"], abs=0.02)


@pytest.fixture
def rerun(tmp_path, monkeypatch):
    """A copy of the results that stands for a complete run, which the script compares with the stored ones."""
    stored = compare_study.RESULTS
    shutil.copytree(stored, tmp_path / "results")
    monkeypatch.setattr(compare_study, "committed", lambda name: (stored / name).read_bytes())
    monkeypatch.setattr(compare_study, "RESULTS", tmp_path / "results")
    return tmp_path / "results"


@STUDIED
def test_a_complete_run_is_compared_with_the_stored_results(rerun, capsys, tmp_path):
    """The script of the workflow `Research` accepts equal results and refuses changed answers and conclusions."""
    compare_study.main(tmp_path / "record.json")
    assert "all conclusions are the same" in capsys.readouterr().out
    record = json.loads((tmp_path / "record.json").read_text(encoding="utf-8"))["differences"]
    assert all(kind["largest"] == 0 for kind in record.values())
    path = rerun / "promotion.json"
    content = path.read_text(encoding="utf-8")
    changed = json.loads(content)
    changed["checks"][0]["passed"] = not changed["checks"][0]["passed"]
    path.write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(SystemExit, match="promotion/checks/0/passed"):
        compare_study.main()
    path.write_text(content, encoding="utf-8")
    name = "resnet50/original/none/linear/target"
    rewrite(rerun / "parts/resnet50.npz", name, lambda p: np.roll(p, 1, axis=1))
    with pytest.raises(SystemExit, match=f"{name}: .* have another class"):
        compare_study.main()


def rewrite(path, name, change):
    with np.load(path) as file:
        content = dict(file)
    content[name] = change(content[name]).astype(content[name].dtype)
    np.savez(path, **content)


@STUDIED
@pytest.mark.parametrize("network", ["mobilenet", "resnet50", "dinov2"])
def test_altered_confidence_is_found_although_every_class_stays_the_same(rerun, network):
    """Probabilities that are moved towards equal ones keep their order, so neither a class nor an accuracy changes."""
    name = f"{network}/all/none/linear/target"
    with np.load(rerun / f"parts/{network}.npz") as file:
        before = file[name].astype(float)
    for weight in (0.99, 0.02):
        rewrite(rerun / f"parts/{network}.npz", name, lambda p, w=weight: (1 - w) * p + w / 3)
        with np.load(rerun / f"parts/{network}.npz") as file:
            after = file[name].astype(float)
        assert np.array_equal(before.argmax(axis=1), after.argmax(axis=1))
        with pytest.raises(SystemExit, match=f"{name}: probability, ") as raised:
            compare_study.main()
        assert "have another class" not in str(raised.value)
        shutil.copyfile(summarise.RESULTS / f"parts/{network}.npz", rerun / f"parts/{network}.npz")


def test_a_p_value_of_the_novelty_test_may_change_by_one_rank_and_not_by_five():
    """It is a rank among the calibration scores, so rounding of two nearly equal scores moves it by a whole step."""
    p = np.array([1, 88, 216]) / 216
    for name, key in (("reference/resnet50.npz", "plantvillage/source"), ("parts/resnet50.npz", "scores/a/novelty_p")):
        for ranks, excessive in ((1, False), (5, True)):
            (found,) = compare_study.array_differences(name, {key: p}, {key: p + np.array([0, ranks / 216, 0])})
            assert (found.kind, found.excessive) == ("p-value of the novelty test", excessive)


@STUDIED
def test_altered_confidence_of_an_evaluated_bundle_is_found(rerun):
    bundles = json.loads((rerun / "deployment.json").read_text(encoding="utf-8"))["bundles"]
    for role, bundle in bundles.items():
        path = rerun / f"evidence/{bundle['evidence']}.npz"
        content = path.read_bytes()
        rewrite(path, "probabilities", lambda p: 0.9 * p + 0.1 / 3)
        with pytest.raises(SystemExit, match=f"evidence of the method {role}: probabilities: probability"):
            compare_study.main()
        path.write_bytes(content)


def places(value, path=()):
    """Every value of a result file with the containers that lead to it."""
    for key, member in value.items() if isinstance(value, dict) else enumerate(value):
        if isinstance(member, dict | list):
            yield from places(member, (*path, key))
        else:
            yield (*path, key), value, key, member


@STUDIED
@pytest.mark.parametrize("name", [n for n in compare_study.stored_files() if n.endswith(".json")])
def test_a_change_of_any_stored_number_or_text_is_found(name):
    """For every kind of entry of every result file, one entry is moved beyond its limit, and another within it."""
    stored = json.loads((summarise.RESULTS / name).read_text(encoding="utf-8"))
    path, seen = (name.removesuffix(".json"),), set()
    compared = {d.where: d for d in compare_study.differences(stored, stored, path)}
    assert compared and not any(d.excessive for d in compared.values())
    rng = np.random.default_rng(0)
    entries = list(places(stored))
    for i in rng.permutation(len(entries)):
        keys, holder, key, member = entries[i]
        where = "/".join(map(str, (*path, *keys)))
        about = compared.get(where), tuple(k for k in keys if isinstance(k, str))[-1:]
        if about[0] is None or (about[0].kind, about[1]) in seen:
            continue  # a description of the machine, or an entry like one that was tested
        seen.add((about[0].kind, about[1]))
        limit = about[0].limit
        if isinstance(member, bool | str | None):
            changes = [(None if member is not None else "x", True)]
        else:
            changes = [(member + 1.01 * limit + 1e-9, True), (member - 1.01 * limit - 1e-9, True)]
            changes += [(member + 0.99 * limit, False)] if limit else []
        for value, excessive in changes:
            holder[key] = value
            again = json.loads(json.dumps(stored))
            holder[key] = member
            original = json.loads((summarise.RESULTS / name).read_text(encoding="utf-8"))
            found = [d.where for d in compare_study.differences(original, again, path) if d.excessive]
            assert found == ([where] if excessive else []), (where, member, value)


@STUDIED
def test_a_missing_value_or_array_is_found(rerun):
    matrix = json.loads((rerun / "matrix.json").read_text(encoding="utf-8"))
    del matrix["mobilenet/all/none/linear"]["test"]["brier"]
    (rerun / "matrix.json").write_text(json.dumps(matrix), encoding="utf-8")
    with np.load(rerun / "parts/dinov2.npz") as file:
        content = dict(file)
    del content["dinov2/all/none/linear/plantdoc"]
    np.savez(rerun / "parts/dinov2.npz", **content)
    with pytest.raises(SystemExit) as raised:
        compare_study.main()
    assert "linear/test/brier: missing value" in str(raised.value)
    assert "parts/dinov2.npz: missing array" in str(raised.value)
