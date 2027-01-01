import warnings

import numpy as np
import pytest
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight

from potato_leaf.classifiers import KINDS, NEWTON, Classifier, fit, fit_linear, projection
from potato_leaf.config import load_params
from potato_leaf.evaluate import leaf_scores, summarise
from potato_leaf.novelty import Novelty, chance_below, fit_novelty, simultaneous_bounds

SETTINGS = load_params()["classifiers"]


def blobs(n=300, d=12, seed=0, strength=1.5):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 3, n)
    return rng.normal(size=(n, d)) + strength * np.eye(3, d)[y], y


def grouped(n=240, d=90, seed=0):
    """Three classes in more columns than the classifiers keep, two photographs of every leaf."""
    X, y = blobs(n, d, seed, 4)
    return np.repeat(X, 2, axis=0) + np.random.default_rng(seed).normal(0, 0.1, (2 * n, d)), *np.repeat(
        [y, np.arange(n)], 2, axis=1
    )


def reduced(X):
    """What the last three kinds are trained on, from scikit-learn itself."""
    z = StandardScaler().fit_transform(X)
    return PCA(64, svd_solver="full").fit(z), z


def test_linear_gives_the_same_probabilities_as_scikit_learn():
    X, y = blobs()
    model = LogisticRegression(alpha=10.0, class_weight="balanced", **NEWTON).fit((X - X.mean(0)) / X.std(0), y)
    expected = model.predict_proba((X - X.mean(0)) / X.std(0))
    np.testing.assert_allclose(fit_linear(X, y, 10.0).probabilities(X), expected, atol=1e-8)


def test_the_linear_classifier_minimises_its_objective():
    """The gradient of the penalised and weighted loss is zero, so the result does not depend on the path to it."""
    X, y, _ = grouped(300, 400)
    alpha, model = 100.0, fit_linear(X, y, 100.0)
    z, weight = (X - model.mean) / model.scale, compute_sample_weight("balanced", y)
    residual = weight[:, None] * (model.probabilities(X) - np.eye(3)[y])
    assert np.abs(z.T @ residual + alpha * model.weights).max() < 1e-7 * len(y)
    assert np.abs(residual.sum(axis=0)).max() < 1e-7 * len(y)


def test_the_projection_is_a_principal_component_analysis():
    X, _, _ = grouped()
    mean, axes = projection(X)
    pca, z = reduced(X)
    np.testing.assert_allclose(np.abs((X - mean) @ axes), np.abs(pca.transform(z)), atol=1e-8)
    narrow = X[:, :10]
    mean, axes = projection(narrow)
    np.testing.assert_allclose((narrow - mean) @ axes, StandardScaler().fit_transform(narrow))


def test_svm_mlp_and_forest_agree_with_scikit_learn():
    X, y, leaves = grouped()
    mean, axes = projection(X)
    z, new = (X - mean) @ axes, blobs(200, 90, 1, 4)[0]
    w = (new - mean) @ axes

    svc = SVC(C=10, class_weight="balanced", decision_function_shape="ovo").fit(z, y)
    ours = fit("svm", X, y, leaves, SETTINGS)
    np.testing.assert_allclose(ours.margins(new), svc.decision_function(w), atol=1e-4)
    assert np.mean(ours.probabilities(new).argmax(1) == svc.predict(w)) > 0.95

    mlp = MLPClassifier((64,), alpha=1.0, max_iter=60, tol=0, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mlp.fit(z, y, compute_sample_weight("balanced", y))
    np.testing.assert_allclose(fit("mlp", X, y, leaves, SETTINGS).probabilities(new), mlp.predict_proba(w), atol=1e-8)

    forest = RandomForestClassifier(100, min_samples_leaf=2, class_weight="balanced", random_state=0).fit(z, y)
    found = fit("forest", X, y, leaves, SETTINGS).probabilities(new)
    np.testing.assert_allclose(found, forest.predict_proba(w), atol=1e-6)


@pytest.mark.parametrize("kind", KINDS)
def test_every_classifier_survives_a_round_trip_and_learns(kind, tmp_path):
    X, y, leaves = grouped()
    train = leaves < 160
    model = fit(kind, X[train], y[train], leaves[train], SETTINGS)
    p = model.probabilities(X[~train])
    assert p.shape == ((~train).sum(), 3)
    np.testing.assert_allclose(p.sum(axis=1), 1)
    assert np.mean(p.argmax(axis=1) == y[~train]) > 0.6
    model.save(tmp_path / "c.npz")
    again = Classifier.load(tmp_path / "c.npz")
    assert type(again) is KINDS[kind]
    np.testing.assert_array_equal(again.probabilities(X), model.probabilities(X))
    # the order in which the photographs are asked about changes nothing
    np.testing.assert_allclose(model.probabilities(X[~train][:1]), p[:1], atol=1e-12)


SETTING = {"neighbours": 5, "confidence": 0.95}


def source(rng, n, spread=1.0):
    centre = 3 + rng.normal(size=(n, 20)) * np.linspace(1, 0.1, 20) * spread
    return np.repeat(centre, 4, axis=0) + 0.1 * rng.normal(size=(4 * n, 20)), np.repeat(np.arange(n), 4)


def test_novelty_on_average_over_the_training_leaves(tmp_path):
    """`p_value` is uniform when new training leaves are drawn for every new photograph."""
    rng, p = np.random.default_rng(1), []
    for seed in range(300):
        X, leaves = source(rng, 60)
        p.append(fit_novelty(X, leaves, SETTING, seed).p_value(source(rng, 20)[0][::4]))
    for level in (2 / 31, 8 / 31, 20 / 31):  # the p-values that 30 calibration leaves can give
        assert abs(np.mean(np.array(p) <= level + 1e-9) - level) < 0.02
    model = fit_novelty(X, leaves, SETTING, 0)
    assert (len(model.leaves), len(model.calibration)) == (30, 30)
    assert model.p_value(-X[:10]).max() == model.p_value(-X[:10]).min() == 1 / 31
    model.save(tmp_path / "n.npz")
    again = Novelty.load(tmp_path / "n.npz")
    np.testing.assert_array_equal(again.p_value(X), model.p_value(X))
    np.testing.assert_array_equal(again.bound(X), model.bound(X))


def test_the_bound_holds_for_all_photographs_of_most_training_sets():
    """Given the training leaves, `bound` is a valid p-value at all levels together in about 95% of the draws."""
    rng, valid, plain = np.random.default_rng(2), [], []
    for _ in range(1000):
        # scores are uniform numbers here, and the share of new ones above a calibration score is known
        calibration = np.sort(rng.random(50))[::-1]
        chance = 1 - np.append(calibration, 0)  # that a new score lies above the i-th highest, and i is counted
        valid.append(np.all(chance[:-1] <= simultaneous_bounds(50, 0.95)))
        plain.append(np.all(chance[:-1] <= np.arange(1, 51) / 51))
    assert 0.93 < np.mean(valid) < 0.97
    assert np.mean(plain) < 0.2  # the plain p-value makes no such promise


def test_the_exact_probability_of_the_bounds():
    # two uniform numbers: P(smaller <= a, larger <= b) = b^2 - (b - a)^2
    assert chance_below([0.3, 0.8]) == pytest.approx(0.8**2 - 0.5**2)
    assert chance_below([1.0, 1.0, 1.0]) == pytest.approx(1)
    bounds = simultaneous_bounds(269, 0.95)
    assert np.all(np.diff(bounds) > 0)
    assert np.all(bounds > np.arange(1, 270) / 270)
    draws = np.sort(np.random.default_rng(0).random((20000, 269)), axis=1)
    assert np.mean(np.all(draws <= bounds, axis=1)) == pytest.approx(0.95, abs=0.006)


def test_intervals_resample_leaves_and_not_photographs():
    # 100 leaves per class; all four photographs of a leaf share the same outcome
    labels = np.repeat([0, 1, 2], 400)
    leaves = np.repeat(np.arange(300), 4)
    right = np.repeat(np.random.default_rng(0).random(300) < 0.8, 4)
    votes = np.where(right, labels, (labels + 1) % 3)
    p = np.eye(3)[votes][None]
    assert [len(g) for g in leaf_scores(votes[None] == labels, labels, leaves)] == [100, 100, 100]
    result = summarise(p, labels, leaves, 4000, 0)["accuracy"]
    assert result["value"] == round(right.mean(), 4)
    expected = 2 * stats.norm.ppf(0.975) * np.sqrt(0.8 * 0.2 / 300)
    assert abs((result["high"] - result["low"]) / expected - 1) < 0.15
