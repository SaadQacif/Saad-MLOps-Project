"""The whole study from stored features to result tables, on simulated photographs with a known answer."""

import json

import numpy as np
import pandas as pd
import pytest

from potato_leaf import CLASSES
from potato_leaf.config import load_params
from potato_leaf.novelty import fit_novelty
from potato_leaf.predict import checksum
from potato_leaf.shift import (
    experiment,
    figures,
    gate,
    metrics,
    neighbours,
    occlusion,
    reference,
    summarise,
    tables,
    track,
)
from potato_leaf.shift.experiment import Data, drawn, evaluate, one_per_group
from potato_leaf.shift.models import ALIGNMENTS, NETWORKS, Cell, fitted, matrix
from potato_leaf.shift.perturb import FACTORS

WIDTH = 12
SIZES = {"adaptation": 180, "selection": 60, "calibration": 90, "test": 120, "replication": 60}
SETTINGS = load_params("params.yaml")["classifiers"]
DESIGN = {"alpha": [100], "shrinkage": [0.1], "sizes": [30], "skewed": 50, "labelled": [30], "draws": 1}


def simulated(seed):
    """Features of 270 source photographs of 135 leaves and of the target, whose mean and scale differ."""
    rng = np.random.default_rng(seed)
    centres = np.eye(3, WIDTH) * 3
    labels = np.repeat(np.arange(3), [110, 110, 50])
    x = centres[labels] + rng.normal(size=(len(labels), WIDTH))
    manifest = pd.DataFrame({"leaf_id": np.arange(len(labels)) // 2, "label": np.array(CLASSES)[labels]})
    rows = []
    for partition, n in SIZES.items():
        for k in range(n):
            name = f"{partition}{k}"
            rows.append((partition, name, f"{partition}-{k // 6}", CLASSES[k // 6 % 3]))
    table = pd.DataFrame(rows, columns=["partition", "file", "group", "label"])
    table["sha256"] = [f"{i:064x}" for i in range(len(table))]
    number = table.group.str.split("-").str[1].astype(int) // 3 % 3  # the healthy leaves have days of their own
    table["day"] = [f"2023-0{1 + (c == 'healthy')}-1{d}" for c, d in zip(table.label, number, strict=True)]
    y = np.array([CLASSES.index(c) for c in table.label])
    target = 1.5 * (centres[y] + rng.normal(size=(len(y), WIDTH))) + 5 * np.eye(1, WIDTH)  # towards the first class
    versions = ("color", "segmented", "swapped", "camera", "photometric", "swapped_test")
    arrays = {f"source/{v}": x + rng.normal(0, 0.1, x.shape) for v in versions}
    arrays |= {f"changed/{f}": x[::2] + rng.normal(0, 1, x[::2].shape) for f in FACTORS}
    return arrays | {"target": target, "plantdoc": target[:40]}, manifest, table


def write_evidence(folder, table, rules):
    """What the step `deployment` leaves for the three bundles, with the stored probabilities as their answers."""
    (folder / "results/evidence").mkdir()
    stored, found, steps = summarise.Stored(), {"bundles": {}}, ("decoding", "preparation", "network")
    rows = np.isin(stored.partition, gate.PARTITIONS)
    for title, cell in summarise.focus(stored).items():
        p = stored.arrays[f"{cell.name}/target"][rows]
        cost = {"latency_ms": 60.0, "latency_ms_95": 80.0, "memory_mb": 300}
        cost |= {"parts_ms": dict.fromkeys((*steps, "served classifier", "novelty test"), 1.0)}
        evidence = gate.External(
            model=title,
            bundle="b" * 64,
            manifest=checksum(folder / "targets.csv"),
            rules=rules,
            evaluator={},
            cost=cost,
            false_alarm=0.01,
            photographs=table.sha256.to_numpy(dtype=str)[rows],
            probabilities=p / p.sum(axis=1, keepdims=True),
            familiarity=np.full(rows.sum(), 0.5),
        )
        identity = evidence.save(folder / "results/evidence")
        found["bundles"][title] = {"evidence": identity, "cost": cost, "bundle_mb": 20.0}
    (folder / "results/deployment.json").write_text(json.dumps(found))


def test_the_study_runs_from_features_to_tables(tmp_path, monkeypatch, store):
    parts = tmp_path / "results/parts"
    parts.mkdir(parents=True)
    _, manifest, table = simulated(0)
    novelty = {"neighbours": 5, "confidence": 0.95}
    for k, network in enumerate(NETWORKS):
        data = Data(simulated(k)[0], manifest, table)
        cells = [c for c in matrix() if c.network == network]
        arrays = {f"{c.name}/{key}": v for c in cells for key, v in evaluate(c, data, SETTINGS).items()}
        arrays |= {f"scores/{key}": v for key, v in experiment.distance_scores(data, novelty).items()}
        added = experiment.exploratory(data, network, SETTINGS)
        arrays |= {f"{network}/exploratory/{key}": v for key, v in added.items()}
        rng = np.random.default_rng(k)
        arrays |= {"properties": rng.random((len(table), 4)), "severity": rng.random(len(data.first))}
        np.savez(parts / f"{network}.npz", **arrays)
        cost = {"one image on one thread": {"latency_ms": 20.0, "memory_mb": 300}}
        cost |= {"outputs": WIDTH, "file_mb": 1.0, "seconds": 60, "peak_memory_mb": 1000, "difference_from_torch": 1e-6}
        cost |= {"machine": {"processor": "P", "cores": 4}}
        design = DESIGN | {"sizes": [30, 90]}
        measured = experiment.sensitivity(data, network, SETTINGS, design, lambda *a, **k: None)
        record = {
            "distances": experiment.distances(data),
            "features": cost | {"features": network},
            "seconds": {"a method": 30, "another": 60},
            "sensitivity": measured,
        }
        (parts / f"{network}.json").write_text(json.dumps(record))
        squares = (len(data.first), occlusion.CELLS**2)
        odds = {a: rng.normal(size=(squares[0], squares[1] + 1)) for a in ("original", "background", "all")}
        occlusion.store(network, odds, rng.random(squares), tmp_path / "results/occlusion")
        (tmp_path / "results/reference").mkdir(exist_ok=True)
        values = reference.novelty_references(data, novelty)
        np.savez(tmp_path / f"results/reference/{network}.npz", **values)
        overlap = reference.overlap(data.source["color"][data.first], data["adaptation"], (1, 100))
        (tmp_path / f"results/reference/{network}.json").write_text(json.dumps({"overlap": overlap}))
    monkeypatch.setattr(summarise, "MEASURED", tmp_path / "results")
    monkeypatch.setattr(summarise, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(summarise, "load_manifest", lambda: manifest)
    monkeypatch.setattr(summarise, "targets", lambda: table)
    monkeypatch.setattr(occlusion, "load_manifest", lambda: manifest)
    monkeypatch.setattr(occlusion, "OUTPUT", tmp_path / "results/occlusion")
    table.to_csv(tmp_path / "targets.csv", index=False)
    monkeypatch.setattr(summarise, "TARGETS", tmp_path / "targets.csv")
    seconds = pd.Series(np.arange(len(table)) * 7 + 20 * (np.arange(len(table)) // 6))
    taken = (pd.Timestamp("2023-02-02") + pd.to_timedelta(seconds, "s")).dt.strftime("%Y:%m:%d %H:%M:%S")
    neighbours.times(table.assign(collection="a"), taken).to_csv(tmp_path / "times.csv", index=False)
    monkeypatch.setattr(summarise, "TIMES", tmp_path / "times.csv")
    pairs = {"pairs": 1, "with different classes": 0, "by partitions": {"calibration / test": 1}}
    similar = {"similar pairs in different partitions": {str(v): pairs for v in neighbours.LIKENESS}}
    (tmp_path / "results/neighbours.json").write_text(json.dumps(similar))
    web = pd.DataFrame({"label": table.label[:40], "group": np.arange(40) // 2, "confirmed": np.arange(40) % 2 == 0})
    web.to_csv(tmp_path / "plantdoc.csv")
    monkeypatch.setattr(summarise, "PLANTDOC", tmp_path / "plantdoc.csv")
    monkeypatch.setattr(summarise.Stored.__init__, "__defaults__", (parts,))
    limits = load_params(summarise.HOME / "params.yaml")["promotion"] | {"group": 6}
    monkeypatch.setattr(summarise, "load_params", lambda path: load_params(path) | {"promotion": limits})
    write_evidence(tmp_path, table, limits)
    summarise.main()
    monkeypatch.setattr(figures, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(figures, "FIGURES", tmp_path / "figures")
    monkeypatch.setattr(figures, "VECTOR", tmp_path / "vector")
    figures.main()
    assert len(list((tmp_path / "figures").glob("*.png"))) == len(list((tmp_path / "vector").glob("*.pdf"))) == 8
    monkeypatch.setattr(track, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(track, "TARGETS", tmp_path / "targets.csv")
    track.main()
    track.main()
    runs = store.search_runs(experiment_names=[track.NAME])
    assert len(runs) == len(matrix()), "a repeated call adds nothing"
    found = {p.stem: json.loads(p.read_text()) for p in (tmp_path / "results").glob("*.json")}
    assert set(found["matrix"]) == {c.name for c in matrix()}
    assert found["matrix"]["mobilenet/all/none/linear"]["test"]["photographs"] == SIZES["test"]
    assert found["matrix"]["mobilenet/all/none/linear"]["plantdoc, confirmed"]["photographs"] == 20
    tested = found["hypotheses"]["test"]
    assert set(tested) == {"H1 representation", "H2 background randomization", "H3 covariance alignment"}
    assert tested["H3 covariance alignment"]["difference"] > 0.05, "only the first two moments moved"
    assert all(v["p_holm"] >= v["p"] for v in tested.values())
    alone = [found["contrasts"][f"{n}: CORAL against no alignment"]["test"]["difference"] for n in NETWORKS]
    assert np.mean(alone) == pytest.approx(tested["H3 covariance alignment"]["difference"])
    assert (
        found["networks"]["dinov2"]["distances"]["coral"]["mmd2"]
        < 0.2 * (found["networks"]["dinov2"]["distances"]["none"]["mmd2"])
    )
    final = found["selective"][found["focus"]["final"]]
    for entry in final["certified"]:
        assert entry["threshold"] is None or 0 <= entry["test"]["coverage"] <= 1
    sets = found["calibration"][found["focus"]["baseline"]]["test"]["conformal"]
    assert sets["target"]["coverage"] > 0.75
    monkeypatch.setattr(tables, "RESULTS", tmp_path / "results")
    made = tables.everything(tables.load())
    limits = [e for cell in set(found["focus"].values()) for e in found["selective"][cell]["certified"]]
    assert made["rejections"].count("\n") == 1 + 3 * sum(e["threshold"] is not None for e in limits)
    filled = {name: text for name, text in made.items() if name not in ("rejections", "risk_by_class")}
    assert len(filled) == 34 and not [n for n, text in filled.items() if text.count("\n") < 3 or "nan" in text]
    decision = found["promotion"]
    assert decision["served"] == "baseline" and len(decision["checks"]) == 12
    assert all(len(alone_["checks"]) == 7 for alone_ in decision["alone"].values())
    assert decision["promoted"] == all(c["passed"] for c in decision["checks"])
    groups = [entry["calibration groups"] for entry in found["pauses"].values()]
    assert groups == sorted(groups, reverse=True) and groups[0] > groups[-1] >= 3
    added = found["exploratory"]["resnet50"]
    assert added["labels of the second collection"]["replication"]["accuracy"]["value"] > 0.8
    assert "test" not in added["labels of the second collection"]
    assert added["equal shares, coral"]["test"]["against no alignment"]["difference"] > 0.05
    assert all(0.5 < v["detection"]["value"] <= 1 for v in found["parts"]["dinov2/all/coral/linear"].values())
    changes = found["counterfactual"]["dinov2/all/none/linear"]
    assert set(changes) == {"unchanged", *FACTORS}
    assert all(changes[f]["change"]["difference"] <= 0.05 for f in FACTORS), "noise does not help"


@pytest.mark.parametrize("method", ALIGNMENTS)
def test_no_cell_uses_labels_or_photographs_of_the_target_that_the_protocol_forbids(method):
    """Other labels, and other photographs in every partition but `adaptation`, leave the classifier unchanged."""
    arrays, manifest, table = simulated(3)
    data, cell = Data(arrays, manifest, table), Cell("mobilenet", "all", method)
    before = evaluate(cell, data, SETTINGS)
    other = arrays | {"target": arrays["target"].copy()}
    elsewhere = table.partition.to_numpy() != "adaptation"
    other["target"][elsewhere] = other["target"][elsewhere] * -5 + 100
    relabelled = table.assign(label=np.roll(table.label, 6))
    after = evaluate(cell, Data(other, manifest, relabelled), SETTINGS)
    np.testing.assert_array_equal(before["plantdoc"], after["plantdoc"])
    np.testing.assert_array_equal(before["source/color"], after["source/color"])
    assert np.isnan(before["target"][~elsewhere]).all(), "the alignment has seen these photographs"
    assert np.isfinite(before["target"][elsewhere]).all()


def test_held_out_photographs_have_no_part_in_their_own_prediction():
    """An extreme change of the photographs of one leaf changes no prediction of its own fold's classifier."""
    arrays, manifest, table = simulated(4)
    cell = Cell("mobilenet")
    before = evaluate(cell, Data(arrays, manifest, table), SETTINGS)["source/color"]
    changed = {k: v.copy() for k, v in arrays.items()}
    for name in ("segmented", "swapped", "camera"):  # versions that are trained on but not evaluated
        changed[f"source/{name}"][:2] += 50
    after = evaluate(cell, Data(changed, manifest, table), SETTINGS)["source/color"]
    np.testing.assert_array_equal(before[:2], after[:2])
    assert not np.array_equal(before[2:], after[2:])


def test_draws_keep_the_requested_class_counts_and_groups_give_one_photograph_each():
    arrays, manifest, table = simulated(5)
    data, rng = Data(arrays, manifest, table), np.random.default_rng(0)
    rows = drawn(data.rows("adaptation"), data.classes, [8, 1, 1], rng)
    assert np.bincount(data.classes[rows]).tolist() == [8, 1, 1]
    assert set(data.partition[rows]) == {"adaptation"}
    single = one_per_group(data.rows("test"), data.groups, rng)
    assert len(single) == len(set(data.groups[single])) == SIZES["test"] // 6


def test_the_sensitivity_analysis_covers_the_design():
    arrays, manifest, table = simulated(6)
    found = experiment.sensitivity(Data(arrays, manifest, table), "mobilenet", SETTINGS, DESIGN, lambda *a, **k: None)
    studies = pd.DataFrame(found).groupby("study").size()
    assert studies["one class has 80% of the adaptation set"] == 6
    assert studies["target labels"] == 2
    assert all(0 <= f["balanced_accuracy"] <= 1 for f in found)


def test_the_stored_square_gives_the_same_network_input_as_the_photograph():
    from PIL import Image

    from potato_leaf.images import preprocess
    from potato_leaf.shift.represent import network_input, pixels, properties

    noise = np.random.default_rng(0).integers(0, 256, (300, 420, 3), dtype=np.uint8)
    array = preprocess(Image.fromarray(noise))
    np.testing.assert_array_equal(network_input(pixels(array)), array)
    leaf = np.full((224, 224, 3), (40, 160, 30), dtype=np.uint8)
    leaf[:56] = (120, 110, 100)
    brightness, contrast, sharpness, green = properties(leaf)
    assert green == 0.75 and contrast > 0 and sharpness > 0 and 100 < brightness < 125


def test_the_features_are_named_by_what_they_depend_on(tmp_path, monkeypatch):
    from potato_leaf.shift import represent

    listed = tmp_path / "targets.csv"
    listed.write_text("one manifest")
    monkeypatch.setattr(represent, "TARGETS", listed)
    names = {n: represent.identifier(n) for n in NETWORKS}
    assert len(set(names.values())) == len(NETWORKS)
    assert represent.identifier("dinov2") == names["dinov2"]
    listed.write_text("another manifest")
    assert represent.identifier("dinov2") != names["dinov2"]


def test_the_novelty_test_is_the_one_of_the_service():
    """It is fitted on the original photographs, although the classifier is trained on all versions."""
    arrays, manifest, table = simulated(5)
    data, setting = Data(arrays, manifest, table), load_params("params.yaml")["novelty"]
    served = fit_novelty(arrays["source/color"], data.leaves, setting, load_params("params.yaml")["train"]["seed"])
    found = experiment.distance_scores(data, setting)
    np.testing.assert_array_equal(found["target/novelty_p"], served.p_value(data.target))


def test_a_reference_with_labels_is_evaluated_on_other_groups():
    """Every group looks different, whatever its class. Only a classifier that has seen the group can name its class."""
    arrays, manifest, table = simulated(6)
    rows = np.flatnonzero(table.partition == "replication")
    group = np.unique(table.group[rows], return_inverse=True)[1]
    arrays["target"][rows] = 20 * np.eye(WIDTH)[group] + np.random.default_rng(0).normal(0, 0.01, (len(rows), WIDTH))
    labels = np.array([CLASSES.index(c) for c in table.label[rows]])
    p = experiment.within(Data(arrays, manifest, table), "replication", SETTINGS)
    assert metrics.balanced_accuracy(p, labels) < 0.6
    seen = fitted("linear", arrays["target"][rows], labels, None, SETTINGS)(arrays["target"][rows])
    assert metrics.balanced_accuracy(seen, labels) == 1, "with the same groups in training the classes are known"
