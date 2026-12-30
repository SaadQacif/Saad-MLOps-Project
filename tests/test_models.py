import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression

from potato_leaf.evaluate import leaf_scores, summarise
from potato_leaf.head import Head, fit_head
from potato_leaf.monitor import check, check_log
from potato_leaf.novelty import Novelty, fit_novelty


def blobs(n=300, d=12, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 3, n)
    return rng.normal(size=(n, d)) + 1.5 * np.eye(3, d)[y], y


def test_head_gives_the_same_probabilities_as_scikit_learn(tmp_path):
    X, y = blobs()
    head = fit_head(X, y, 10.0)
    model = LogisticRegression(alpha=10.0, class_weight="balanced", max_iter=5000).fit((X - X.mean(0)) / X.std(0), y)
    expected = model.predict_proba((X - X.mean(0)) / X.std(0))
    np.testing.assert_allclose(head.probabilities(X), expected, atol=1e-8)
    head.save(tmp_path / "head.npz")
    np.testing.assert_array_equal(Head.load(tmp_path / "head.npz").probabilities(X), head.probabilities(X))


def test_novelty_p_values_are_uniform_for_new_leaves_of_the_same_kind(tmp_path):
    rng = np.random.default_rng(1)

    def photographs(n):
        centre = 3 + rng.normal(size=(n, 20)) * np.linspace(1, 0.1, 20)
        return np.repeat(centre, 4, axis=0) + 0.1 * rng.normal(size=(4 * n, 20)), np.repeat(np.arange(n), 4)

    X, leaves = photographs(400)
    model = fit_novelty(X, leaves % 3, leaves, neighbours=5, seed=0)
    assert model.leaves.shape == (400, 20)
    p = model.p_value(photographs(2000)[0])
    for level in (0.01, 0.05, 0.2, 0.5):
        assert abs(np.mean(p <= level) - level) < 0.25 * level + 0.01
    assert model.p_value(-X[:10]).max() == model.p_value(-X[:10]).min() == 1 / (len(X) + 1)
    model.save(tmp_path / "n.npz")
    np.testing.assert_array_equal(Novelty.load(tmp_path / "n.npz").p_value(X), model.p_value(X))


def test_monitor_keeps_its_false_alarm_rate_and_sees_a_change():
    rng = np.random.default_rng(2)
    quiet = np.mean([check(rng.uniform(size=32), 0.05)["alarm"] for _ in range(2000)])
    assert quiet < 0.05 + 3 * np.sqrt(0.05 * 0.95 / 2000)
    changed = np.mean([check(rng.uniform(size=32) ** 4, 0.05)["alarm"] for _ in range(200)])
    assert changed > 0.95
    assert not check(1 - rng.uniform(size=32) ** 4, 0.05)["alarm"]


def test_monitor_reads_the_log(tmp_path):
    log = tmp_path / "log.jsonl"
    assert check_log(log, 4, 0.01)["status"] == "too few predictions"
    log.write_text('{"label": "healthy", "familiarity": 0.0005}\n' * 10)
    report = check_log(log, 8, 0.01)
    assert report["alarm"]
    assert report["predicted"]["healthy"] == 8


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
