"""The methods of the study on domain shift, on data where the right answer is known."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from PIL import Image, ImageEnhance, ImageOps
from sklearn.covariance import ledoit_wolf

from potato_leaf.data import load_manifest
from potato_leaf.shift import align, audit, metrics, occlusion, selective


def sample(seed, n=400, d=6):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, d)) @ rng.normal(size=(d, d)) + rng.normal(size=d)


@pytest.mark.parametrize("method", ["coral", "transport"])
def test_the_mean_and_the_covariance_of_the_target_are_reached(method):
    source, target = sample(0), sample(1, 300)
    moved = align.align(source, target, method, shrinkage=0)(source)
    np.testing.assert_allclose(moved.mean(axis=0), target.mean(axis=0), atol=1e-8)
    np.testing.assert_allclose(np.cov(moved.T, bias=True), np.cov(target.T, bias=True), rtol=1e-6, atol=1e-6)


def test_the_transport_map_moves_the_features_least():
    source, target = sample(2), sample(3)
    moved = {m: align.align(source, target, m, shrinkage=0)(source) for m in ("coral", "transport")}
    cost = {m: ((x - source) ** 2).sum(axis=1).mean() for m, x in moved.items()}
    assert cost["transport"] < cost["coral"]
    # The cost is the squared Bures-Wasserstein distance between the two normal distributions.
    (a, before, _), (b, after, _) = align.covariance(source, 0), align.covariance(target, 0)
    root = align.power(before, 0.5)
    distance = ((a - b) ** 2).sum() + np.trace(before + after - 2 * align.power(root @ after @ root, 0.5))
    assert cost["transport"] == pytest.approx(distance)


@pytest.mark.parametrize("method", align.METHODS)
def test_nothing_moves_between_equal_samples(method):
    x = sample(4)
    np.testing.assert_allclose(align.align(x, x, method, shrinkage=0)(x), x, atol=1e-6)


def test_the_shrinkage_is_the_one_of_ledoit_and_wolf():
    x = sample(5, n=40, d=30)
    _, matrix, intensity = align.covariance(x)
    expected, wanted = ledoit_wolf(x)
    assert intensity == pytest.approx(wanted)
    np.testing.assert_allclose(matrix, expected)


@settings(max_examples=30, deadline=None)
@given(st.integers(0, 10_000), st.integers(3, 12), st.sampled_from(align.METHODS))
def test_fewer_photographs_than_features_give_a_finite_map(seed, n, method):
    source, target = sample(seed, n, 20), sample(seed + 1, n, 20)
    moved = align.align(source, target, method)(source)
    assert np.isfinite(moved).all()
    assert np.abs(moved).max() < 1e3 * (np.abs(source).max() + np.abs(target).max())


def test_alignment_can_reverse_the_classes():
    """The class shares differ, the class means do not. Matching the total mean then moves both classes away."""
    rng = np.random.default_rng(6)
    means = np.array([[-2.0, 0], [2.0, 0]])
    source_labels, target_labels = rng.random(4000) < 0.5, rng.random(4000) < 0.95
    source = means[source_labels.astype(int)] + rng.normal(size=(4000, 2))
    target = means[target_labels.astype(int)] + rng.normal(size=(4000, 2))
    moved = align.align(source, target, "mean")(source)
    cut = (moved[source_labels, 0].mean() + moved[~source_labels, 0].mean()) / 2
    before, after = ((target[:, 0] > c) == target_labels for c in (0, cut))
    recall = [before[~target_labels].mean() + before[target_labels].mean() for before in (before, after)]
    assert recall[0] / 2 > 0.95
    assert recall[1] / 2 < 0.85


@pytest.mark.parametrize("method", ["coral", "transport"])
def test_a_coordinate_without_variance_is_only_shifted(method):
    """ResNet-50 has features that are zero in every training photograph. Rounding errors must not replace them."""
    rng = np.random.default_rng(8)
    mix = rng.normal(size=(1024, 1024)) / 32
    source, target = (np.maximum(rng.normal(size=(n, 1024)) @ mix, 0) for n in (1200, 300))
    constant = rng.choice(1024, 40, replace=False)
    source[:, constant], target[:, constant] = 0, 0
    move, other = (align.align(source, rows, method) for rows in (target, target[::-1]))  # the same set of rows
    assert np.ptp(move(source)[:, constant], axis=0).max() == 0
    assert np.abs(move(source) - other(source)).max() < 1e-9
    _, wanted, _ = align.covariance(target)
    _, before, _ = align.covariance(source)
    rest = np.setdiff1d(np.arange(1024), constant)
    assert np.allclose((move.matrix.T @ before @ move.matrix)[np.ix_(rest, rest)], wanted[np.ix_(rest, rest)])


def test_the_discrepancy_is_found_and_its_p_value_is_valid():
    a = sample(7, 120)
    assert align.mmd_test(a, a[::-1] + 1.0, 99)[1] == pytest.approx(0.01)
    rng = np.random.default_rng(8)
    p = [align.mmd_test(rng.normal(size=(30, 3)), rng.normal(size=(40, 3)), 49, seed)[1] for seed in range(100)]
    assert np.mean(np.array(p) <= 0.1) < 0.2


def test_domains_that_cannot_be_told_apart_have_distance_zero():
    x = sample(9, 600)
    groups = np.arange(300)
    assert align.proxy_distance(x[:300], x[300:], groups, groups) < 0.4
    assert align.proxy_distance(x[:300], x[300:] + 9, groups, groups) > 1.9


def curve_by_hand(correct, score):
    """The definition, one threshold at a time."""
    points = []
    for t in sorted(set(score), reverse=True):
        answered = score >= t
        points.append((answered.mean(), 1 - correct[answered].mean()))
    return points


@settings(max_examples=60, deadline=None)
@given(st.integers(0, 10_000), st.integers(1, 40), st.integers(1, 12))
def test_the_risk_coverage_curve_follows_its_definition(seed, n, values):
    rng = np.random.default_rng(seed)
    correct, score = rng.random(n) < 0.7, rng.integers(0, values, n).astype(float)
    coverage, risk = selective.risk_coverage(correct, score)
    np.testing.assert_allclose(list(zip(coverage, risk, strict=True)), curve_by_hand(correct, score))
    assert coverage[-1] == 1
    area, excess = selective.area_under_risk(correct, score)
    assert 0 <= area <= 1 and excess >= -1e-12
    order = rng.permutation(n)
    assert selective.area_under_risk(correct[order], score[order]) == pytest.approx((area, excess))
    assert selective.area_under_risk(correct, np.exp(score))[0] == pytest.approx(area)


def test_the_best_order_of_the_answers_has_no_excess_area():
    correct = np.array([1, 1, 1, 0, 0], dtype=bool)
    assert selective.area_under_risk(correct, np.array([5, 4, 3, 2, 1.0]))[1] == pytest.approx(0)
    assert selective.coverage_at_risk(correct, np.array([5, 4, 3, 2, 1.0]), 0.25) == pytest.approx(0.8)
    assert selective.coverage_at_risk(~correct, np.array([5, 4, 3, 2, 1.0]), 0.25) == 0


def test_a_certified_threshold_rarely_exceeds_the_risk():
    """At every threshold the true risk is just above the limit, so each returned threshold is an error."""
    rng = np.random.default_rng(0)
    wrong = 0
    for _ in range(400):
        level = rng.normal(0, 0.3, 60)  # groups differ in their error rate
        groups = np.repeat(np.arange(60), 5)
        correct = rng.random(300) >= np.clip(0.205 + 0.3 * level[groups], 0, 1)
        found = selective.certified_threshold(correct, rng.random(300), groups, np.linspace(0, 0.9, 10), 0.2, 0.05)
        wrong += found is not None
    assert wrong / 400 < 0.05


def test_a_certified_threshold_is_found_when_confident_answers_are_right():
    rng = np.random.default_rng(1)
    score = rng.random(3000)
    correct = rng.random(3000) < 0.4 + 0.6 * score
    found = selective.certified_threshold(correct, score, np.arange(3000), np.linspace(0, 0.95, 20), 0.15, 0.05)
    assert 0.5 <= found <= 0.75
    assert selective.certified_threshold(~correct, score, np.arange(3000), [0.5], 0.15, 0.05) is None


def test_distances_grow_away_from_the_training_photographs():
    rng = np.random.default_rng(2)
    x, labels = rng.normal(size=(200, 5)) + 4, np.repeat([0, 1], 100)
    scores = selective.Distances.fit(x, labels).scores(np.stack([x.mean(axis=0), np.array([4, 4, 4, 4, -40.0])]))
    assert all(s[0] > s[1] for s in scores.values())


def test_the_measures_agree_with_scikit_learn():
    from sklearn import metrics as reference

    rng = np.random.default_rng(3)
    labels, p = rng.integers(0, 3, 500), rng.dirichlet(np.ones(3), 500)
    found, named = metrics.report(p, labels), p.argmax(axis=1)
    assert found["balanced_accuracy"] == pytest.approx(reference.balanced_accuracy_score(labels, named))
    assert found["macro_f1"] == pytest.approx(reference.f1_score(labels, named, average="macro"))
    assert found["log_loss"] == pytest.approx(reference.log_loss(labels, p))
    np.testing.assert_allclose(found["precision"], reference.precision_score(labels, named, average=None))
    np.testing.assert_array_equal(found["confusion"], reference.confusion_matrix(labels, named))
    two = labels < 2
    assert metrics.report(p[two], labels[two])["recall"][2] is None


def test_label_shift_leaves_the_balanced_accuracy_alone():
    rng = np.random.default_rng(4)
    labels = np.repeat([0, 1], [500, 500])
    right = rng.random(1000) < np.where(labels, 0.9, 0.6)
    p = np.eye(2)[np.where(right, labels, 1 - labels)]
    few = np.r_[np.arange(500), np.repeat(np.arange(500, 1000), 9)]
    assert metrics.balanced_accuracy(p[few], labels[few]) == pytest.approx(metrics.balanced_accuracy(p, labels))
    assert metrics.report(p[few], labels[few])["accuracy"] > metrics.report(p, labels)["accuracy"] + 0.05


def test_temperature_scaling_recovers_the_temperature():
    rng = np.random.default_rng(5)
    logits = 2 * rng.normal(size=(20_000, 3))
    p = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    labels = (rng.random(20_000)[:, None] > p.cumsum(axis=1)).sum(axis=1)
    assert metrics.temperature(3 * logits, labels) == pytest.approx(3, rel=0.05)
    assert metrics.calibration_error(p, labels) < 0.02


def test_dependent_photographs_do_not_pass_as_independent_ones():
    """Two equal classifiers whose answers are shared inside groups of ten photographs."""
    rng = np.random.default_rng(6)
    groups, labels = np.repeat(np.arange(60), 10), np.repeat(np.arange(60) % 3, 10)
    grouped, naive = [], []
    for seed in range(120):
        a, b = (np.repeat(rng.random(60) < 0.7, 10) for _ in range(2))
        grouped.append(metrics.compare(a, b, labels, groups, 199, seed)["p"])
        naive.append(metrics.compare(a, b, labels, np.arange(600), 199, seed)["p"])
    assert np.mean(np.array(grouped) <= 0.05) < 0.12
    assert np.mean(np.array(naive) <= 0.05) > 0.3


def test_a_real_difference_is_found_and_its_interval_covers_it():
    rng = np.random.default_rng(7)
    groups, labels = np.repeat(np.arange(300), 2), np.repeat(np.arange(300) % 3, 2)
    found = metrics.compare(rng.random(600) < 0.8, rng.random(600) < 0.6, labels, groups, 999)
    assert found["low"] < 0.2 < found["high"] and found["p"] < 0.01
    assert metrics.compare(labels == 0, labels == 0, labels, groups, 99)["p"] == 1


def test_holm():
    assert metrics.holm({"a": 0.01, "b": 0.04, "c": 0.03}) == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})


def scene(seed, size=300):
    """A picture with structure at several scales, unlike any other seed."""
    rng, layers = np.random.default_rng(seed), []
    for cells in (3, 6, 12, 40):
        noise = Image.fromarray(rng.integers(0, 256, (cells, cells, 3), dtype=np.uint8))
        layers.append(np.asarray(noise.resize((size, size), Image.Resampling.BICUBIC), dtype=float))
    return Image.fromarray(np.average(layers, axis=0, weights=(4, 3, 2, 1)).astype(np.uint8))


@pytest.fixture(scope="module")
def collection(tmp_path_factory):
    folder = tmp_path_factory.mktemp("photographs")
    first = scene(0)
    images = {
        "original": first,
        "smaller": first.resize((160, 160)),
        "mirrored": ImageOps.mirror(first),
        "turned": first.rotate(90, expand=True),
        "darker": ImageEnhance.Brightness(first).enhance(0.8),
        **{f"other {k}": scene(k) for k in range(1, 9)},
    }
    for name, image in images.items():
        image.save(folder / f"{name}.jpg", quality=85)
    paths = [folder / f"{name}.jpg" for name in images]
    return list(images), audit.describe_all([*paths, paths[0]], workers=2)


def test_copies_of_a_photograph_are_found_and_others_are_not(collection):
    names, described = collection
    groups = audit.components(len(described), audit.near_pairs(described))
    copies = [*range(5), len(described) - 1]
    assert set(groups[copies]) == {0}
    assert len(set(groups)) == 1 + sum(n.startswith("other") for n in names)


def test_a_copy_with_another_label_is_a_conflict(collection):
    names, described = collection
    found, _ = audit.summary(described, ["a"] * len(names) + ["b"])
    assert found["identical_files"] == 1
    assert found["photographs_with_conflicting_labels"] == 6
    assert audit.summary(described, ["a"] * len(described))[0]["photographs_with_conflicting_labels"] == 0


@pytest.mark.parametrize(
    ("name", "disease", "other"),
    [
        ("22-late%20blight-advanced%20symptoms%20potato.jpg", "late_blight", []),
        ("1024px-Phytophthora_infestans_potato_%27Dor%C3%A9%27.jpg", "late_blight", []),
        ("potato-blight-phytophora-infestans-close-up-A60HXN.jpg", "late_blight", []),
        ("500px-Tomato_Early_Blight_Leaf.jpg", "early_blight", ["tomato"]),
        ("Potato_Early_Blight_%26_Late_Blight.jpg", "both", []),
        ("0042241.jpg", "none", []),
    ],
)
def test_the_disease_in_a_file_name(name, disease, other):
    assert audit.disease_in_name(name) == (disease, other)


def world(seed, shift=0.0, n=240, d=12):
    """Source and target features with three classes. `shift` moves the target towards the first class."""
    rng = np.random.default_rng(seed)
    means = np.eye(3, d) * 3
    labels = np.arange(n) % 3
    x = means[labels] + rng.normal(size=(n, d))
    target_labels = np.arange(n) % 3
    y = means[target_labels] + rng.normal(size=(n, d))
    return x, labels, y + shift * np.eye(1, d), target_labels


SETTINGS = {
    "linear": {"alpha": 100},
    "svm": {"C": 10, "gamma": "scale"},
    "mlp": {"hidden": 64, "alpha": 1.0, "epochs": 60},
    "forest": {"trees": 100, "leaf": 2},
}


def test_the_order_of_the_photographs_does_not_matter():
    from potato_leaf.shift import models

    x, labels, y, _ = world(5, shift=1.0)
    source, order = (
        {v: x for v in ("color", "segmented", "swapped", "camera")},
        np.random.default_rng(0).permutation(240),
    )
    cell, rows, leaves = models.Cell("mobilenet", "all", "coral"), np.arange(240), np.arange(240)
    first = models.train(cell, source, labels, leaves, rows, y, SETTINGS)(y)
    mixed = {v: a[order] for v, a in source.items()}
    second = models.train(cell, mixed, labels[order], leaves, rows, y[order], SETTINGS)(y)
    np.testing.assert_allclose(first, second, atol=1e-4)


def test_changed_photographs_keep_their_size_and_their_seed():
    from potato_leaf.shift import perturb

    color = scene(20, 256)
    leaf = np.zeros((256, 256, 3), dtype=np.uint8)
    leaf[40:220, 60:200] = np.asarray(color)[40:220, 60:200] // 2 + 100
    images = perturb.perturbed(color, Image.fromarray(leaf), 3)
    assert set(images) == set(perturb.FACTORS)
    assert all(i.size == (256, 256) and i.mode == "RGB" for i in images.values())
    again = perturb.perturbed(color, Image.fromarray(leaf), 3)
    assert all(np.array_equal(np.asarray(images[k]), np.asarray(again[k])) for k in images)


def test_the_occlusion_analysis_separates_the_leaf_from_the_background():
    """A prediction that uses only one part of the image attributes all of its influence to that part."""
    leaf = np.zeros((224, 224, 3), np.uint8)
    leaf[64:160, 64:160] = 200
    outside = occlusion.background(Image.fromarray(leaf))
    assert outside.reshape(7, 7)[2:5, 2:5].max() < 0.03 and outside.sum() == pytest.approx(40, abs=0.5)
    views = occlusion.covered(np.random.default_rng(0).normal(size=(3, 224, 224)).astype(np.float32))
    np.testing.assert_array_equal((views[1:] == 0).all(axis=1).sum(axis=(1, 2)), 32 * 32)
    inside = views[:, :, 64:160, 64:160].sum(axis=(1, 2, 3))
    everything = views.sum(axis=(1, 2, 3))
    assert occlusion.influence(inside[None], np.rint(outside)[None])[0] == pytest.approx(0)
    assert occlusion.influence((everything - inside)[None], np.rint(outside)[None])[0] == pytest.approx(1)


def test_the_log_odds_change_where_probabilities_are_close_to_one():
    p = np.array([[1 - 1e-6, 1e-6], [1 - 1e-9, 1e-9], [1.0, 0.0]])
    odds = occlusion.log_odds(p, np.zeros(3, int))
    np.testing.assert_allclose(odds[:2], [np.log(1e6 - 1), np.log(1e9 - 1)], rtol=1e-6)
    assert np.isfinite(odds[2])


def test_the_occlusion_summary_reads_what_the_analysis_stores(tmp_path, monkeypatch):
    """The classifiers of the fake analysis use the background with different weights."""
    manifest, rng = load_manifest(), np.random.default_rng(0)
    count = manifest.leaf_id.nunique()
    outside = np.tile(np.repeat([0.0, 1.0], (24, 25)), (count, 1))
    for name in occlusion.NETWORKS:
        odds = {}
        for augmentation, weight in {"original": 3.0, "background": 0.5, "all": 1.0}.items():
            change = rng.uniform(0.9, 1.1, (count, 49)) * np.where(outside > 0, weight, 1)
            odds[augmentation] = np.hstack([np.zeros((count, 1)), -change])
        occlusion.store(name, odds, outside, tmp_path)
    monkeypatch.setattr(occlusion, "OUTPUT", tmp_path)
    found = occlusion.summary()["dinov2"]
    assert found["area of the background"]["value"] == pytest.approx(25 / 49)
    assert found["influence of the background"]["original"]["value"] == pytest.approx(75 / 99, abs=0.01)
    difference = found["background randomization against original"]
    assert difference["difference"] == pytest.approx(12.5 / 36.5 - 75 / 99, abs=0.01) and difference["high"] < 0
