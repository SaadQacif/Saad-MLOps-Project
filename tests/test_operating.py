"""Certificates under the real sampling design, weights, policies for abstention, overlap, and the labels."""

import csv
import zlib

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from PIL import Image
from scipy.stats import norm

from potato_leaf import CLASSES
from potato_leaf.config import load_params
from potato_leaf.release import Refused
from potato_leaf.shift import labels, operating, reference, review, selective, summarise


def design(rng, strata, sizes):
    """Groups of several strata with fixed numbers, and photographs that are wrong together within a group."""
    groups = np.repeat(np.arange(len(sizes)), sizes)
    wrong = rng.random(len(sizes))[groups] < strata[groups]
    return groups, ~wrong


# Certificates -----------------------------------------------------------------------------------


def test_every_photograph_is_drawn_with_the_same_probability():
    groups = np.repeat(np.arange(40), np.tile([1, 2, 3, 5], 10))
    drawn = np.zeros(len(groups))
    for seed in range(4000):
        rows = selective.representatives(groups, 5, seed)
        assert len(set(groups[rows])) == len(rows)
        drawn[rows] += 1
    assert np.abs(drawn / 4000 - 0.2).max() < 0.03
    assert len(selective.representatives(groups)) == 40
    with pytest.raises(ValueError, match="at most 4"):
        selective.representatives(groups, 4)


def test_certificates_hold_for_fixed_strata_with_different_error_rates():
    """The mean error rate over the strata is the limit of 20%, and single strata lie far below and above it."""
    rng, strata = np.random.default_rng(0), np.repeat([0.0, 0.05, 0.55], [35, 40, 40])
    strata = strata * 0.2 / strata.mean()
    found = 0
    for _ in range(1500):
        correct = design(rng, strata, np.ones(115, int))[1]
        found += selective.certificate(correct, np.ones(115), 0, 0.2)[2] <= 0.05
    assert found / 1500 <= 0.05


def test_the_certificate_for_photographs_respects_the_sizes_of_the_groups():
    """All errors lie in groups of five. The photographs have an error rate of 20%, and the groups one of 7%."""
    rng, sizes = np.random.default_rng(1), np.repeat([1, 5], [90, 30])
    chance = np.where(sizes == 5, 0.2 * sizes.sum() / 150, 0)
    found = {None: 0, 5: 0}
    for seed in range(400):
        groups, correct = design(rng, chance, sizes)
        for largest in found:
            threshold = selective.certified_threshold(
                correct, np.ones(len(groups)), groups, [0.5], 0.2, 0.05, largest, seeds=(seed,)
            )
            found[largest] += threshold is not None
    assert found[5] / 400 <= 0.05 < 0.5 < found[None] / 400


def test_the_combination_of_all_draws_is_conservative_and_finds_clear_cases():
    rng = np.random.default_rng(2)
    groups = np.repeat(np.arange(100), 3)
    for rate, expected in ((0.02, 0.5), (0.3, None)):
        correct = rng.random(300) >= rate
        result = operating.stability(correct, np.ones(300), groups, [0.5], 0.2, 0.05, None)
        assert result["combined"] == expected and (result["found"] > 0.99) == (expected is not None)
        seeds = range(50)
        again = selective.certified_threshold(correct, np.ones(300), groups, [0.5], 0.2, 0.05, None, seeds)
        assert again == expected


# Theory -----------------------------------------------------------------------------------------


def excess(separation, t):
    """Proposition 3: excess risk of mean alignment for a difference t of the class proportions."""
    half = -separation / 2
    return (norm.cdf(half + t * separation) + norm.cdf(half - t * separation)) / 2 - norm.cdf(half)


def test_the_harm_of_alignment_grows_with_the_difference_of_the_proportions_only():
    t, separation = np.linspace(0, 0.9, 50), np.array([2, 4, 8, 16])
    for value in separation:
        assert (np.diff(excess(value, t)) > -1e-15).all() and excess(value, 0.3) > 0
    np.testing.assert_allclose(100 * excess(separation, 0.25), [2.9, 5.7, 1.1, 0.0], atol=0.05)
    fine = np.linspace(0.1, 20, 2000)
    assert fine[excess(fine, 0.25).argmax()] == pytest.approx(3.7, abs=0.05)
    assert excess(60, 0.5) == pytest.approx(0.25) and excess(60, 0.6) == pytest.approx(0.5)


def test_conformal_sets_cover_with_fixed_strata():
    """Proposition 10, for three strata with very different scores and the rank of the study."""
    rng, sizes, alpha = np.random.default_rng(3), np.array([38, 38, 39]), 0.1
    n, strata = sizes.sum(), np.repeat([0, 1, 2], sizes)
    scale, shift = np.array([0.1, 1, 3]), np.array([0, 1, 9])
    known = np.sort(shift[strata] + scale[strata] * rng.normal(size=(20_000, n)), axis=1)
    new = rng.choice(strata, 20_000)
    limit = known[:, int(np.ceil((n + 1) * (1 - alpha))) - 1]
    covered = np.mean(shift[new] + scale[new] * rng.normal(size=20_000) <= limit)
    assert covered >= 1 - alpha - alpha / n - 0.005

    def stated(stratum):
        """Probabilities of the true class whose order is the reverse of the one of the scores."""
        right = 1 / (1 + np.exp(shift[stratum] + scale[stratum] * rng.normal(size=len(stratum))))
        return np.column_stack([right, (1 - right) / 2, (1 - right) / 2])

    new, truth = np.repeat(strata, 2), np.zeros(2 * n, dtype=int)
    draws = [summarise.conformal(stated(strata), truth[:n], stated(new), truth, 1 - alpha) for _ in range(2000)]
    assert np.mean([d["coverage"] for d in draws]) >= 1 - alpha - alpha / n - 0.004


@settings(max_examples=150, deadline=None)
@given(st.data())
def test_the_conformal_sets_agree_with_a_second_program(data):
    """Equal probabilities are frequent here, and small samples allow no limit below one."""
    rows = st.lists(
        st.sampled_from([(64, 0, 0), (32, 16, 16), (16, 32, 16), (16, 16, 32), (1, 2, 61), (0, 0, 64)]),
        min_size=3,
        max_size=40,
    )
    known, new, tenths = data.draw(rows), data.draw(rows), data.draw(st.sampled_from([5, 8, 9]))
    labels, truth = ([data.draw(st.integers(0, 2)) for _ in r] for r in (known, new))
    truth[:3] = 0, 1, 2
    scores = sorted(64 - row[c] for row, c in zip(known, labels, strict=True))
    rank = -(-(len(known) + 1) * tenths // 10)  # the smallest whole number that is not below (n + 1) * level
    limit = scores[rank - 1] if rank <= len(known) else 64
    sets = [{c for c in range(3) if 64 - row[c] <= limit} for row in new]
    found = summarise.conformal(
        np.array(known) / 64, np.array(labels), np.array(new) / 64, np.array(truth), tenths / 10
    )
    covered = [c in s for s, c in zip(sets, truth, strict=True)]
    assert found["coverage"] == pytest.approx(sum(covered) / len(new))
    for c, value in enumerate(found["coverage_by_class"]):
        members = [x for x, t in zip(covered, truth, strict=True) if t == c]
        assert value == pytest.approx(sum(members) / len(members))
    assert found["mean_size"] == pytest.approx(sum(map(len, sets)) / len(new))
    assert found["single"] == pytest.approx(sum(len(s) == 1 for s in sets) / len(new))


# Weights and policies ---------------------------------------------------------------------------


def test_measures_with_both_weights_follow_their_definition():
    """One group of four wrong photographs and four single right ones."""
    groups, truth = np.array([0, 0, 0, 0, 1, 2, 3, 4]), np.array([0, 0, 0, 0, 0, 0, 1, 1])
    named = np.array([1, 1, 1, 1, 0, 0, 1, 1])
    p = np.where(np.eye(3)[named] == 1, 0.8, 0.1)
    answered = np.array([1, 1, 0, 0, 1, 1, 1, 0], dtype=bool)
    by_photograph = operating.measures(p, truth, groups, answered)
    by_group = operating.measures(p, truth, groups, answered, by_group=True)
    assert by_photograph["balanced_accuracy"] == pytest.approx((2 / 6 + 1) / 2)
    assert by_group["balanced_accuracy"] == pytest.approx((2 / 3 + 1) / 2)
    assert by_photograph["coverage"]["value"] == pytest.approx(5 / 8)
    assert by_group["coverage"]["value"] == pytest.approx((0.5 + 3) / 5)
    assert by_photograph["risk"]["value"] == pytest.approx(2 / 5)
    assert by_group["risk"]["value"] == pytest.approx(0.5 / 3.5)
    none = operating.measures(p, truth, groups, np.zeros(8, bool))
    assert none["risk"] is None and none["coverage"]["value"] == 0


def test_policies_combine_both_decisions():
    stated, familiar = np.array([0.9, 0.9, 0.5, 0.5]), {"field": np.array([True, False, True, False])}
    found = operating.policies(stated, familiar, 0.8)
    assert {k: v.tolist() for k, v in found.items()} == {
        "none": [True] * 4,
        "threshold": [True, True, False, False],
        "novelty, field": [True, False, True, False],
        "novelty, field, and threshold": [True, False, False, False],
    }
    assert not operating.policies(stated, familiar, None)["threshold"].any()


# Overlap ----------------------------------------------------------------------------------------


def test_the_effective_number_of_photographs():
    assert reference.effective_size(np.full(50, 700.0)) == pytest.approx((50, 1 / 50))
    size, largest = reference.effective_size(np.array([0.0, 0, 0, 50]))
    assert size == pytest.approx(1) and largest == pytest.approx(1)
    # normal distributions at the distance 1 leave a share of exp(-1) effective
    x = np.random.default_rng(0).normal(size=400_000)
    assert reference.effective_size(x - 0.5)[0] / len(x) == pytest.approx(np.exp(-1), abs=0.01)


def test_the_estimated_overlap_depends_on_the_penalty_when_the_domains_are_separated():
    rng = np.random.default_rng(1)
    source = rng.normal(size=(200, 20))
    near = reference.overlap(source, rng.normal(size=(200, 20)), (100,))["100"]
    assert near["effective"] > 100 and min(near["errors"]) > 0.3
    far = reference.overlap(source, rng.normal(size=(200, 20)) + 3, (1, 10_000))
    assert far["1"]["errors"] == [0, 0]
    assert far["1"]["effective"] < 0.3 * far["10000"]["effective"]


def test_both_references_of_the_novelty_test(monkeypatch):
    from test_study import simulated

    from potato_leaf.shift.experiment import Data

    data = Data(*simulated(0))
    found = reference.novelty_references(data, {"neighbours": 5, "confidence": 0.95})
    assert set(found) == {"plantvillage/source", "field/source", "field/target", "field/plantdoc"}
    adaptation = data.partition == "adaptation"
    assert np.isnan(found["field/target"][adaptation]).all()
    assert np.mean(found["field/target"][~adaptation] <= 0.05) < 0.2
    assert np.mean(found["plantvillage/source"] <= 0.05) < 0.15


# Labels -----------------------------------------------------------------------------------------


def test_the_share_of_exchanged_labels_is_the_inverse_of_its_effect():
    for true, rate in ((0.9, 0.1), (0.79, 0.4)):
        observed = true * (1 - rate) + (1 - true) * rate
        assert labels.exchange_rate(observed, true) == pytest.approx(rate)
        assert labels.corrected(observed, rate) == pytest.approx(true)
    assert labels.exchange_rate(0.95, 0.9) is None


@pytest.fixture
def sample(tmp_path, monkeypatch):
    rows = [
        (c, p, label, f"{c}-{label}-{g}", f"{c[-1]}{i}{g:02d}{k}")
        for c, p in (("tanzania-2023", "test"), ("tanzania-2025", "replication"), ("tanzania-2023", "calibration"))
        for i, label in enumerate(CLASSES)
        for g in range(6)
        for k in range(2)
    ]
    table = pd.DataFrame(rows, columns=["collection", "partition", "label", "group", "sha256"])
    table.to_csv(tmp_path / "targets.csv", index=False)
    (tmp_path / "originals").mkdir()
    for name in table.sha256:
        shade, exif = zlib.crc32(name.encode()) % 200, Image.Exif()
        exif[0x0132], exif[0x0112] = "2023:02:15 10:00:00", 6  # the time of the photograph, and a turned camera
        Image.new("RGB", (40, 30), (shade, 90, 90)).save(tmp_path / f"originals/{name}.jpg", exif=exif)
    monkeypatch.setattr(labels, "NUMBER", 4)
    labels.main(["draw", str(tmp_path / "kit"), *manifest_of(tmp_path), "--photographs", str(tmp_path / "originals")])
    return tmp_path / "kit"


def manifest_of(folder):
    return ["--manifest", str(folder / "targets.csv")]


def returned(folder, expert, change=lambda label, i: label):
    with open(folder / "key.csv", encoding="utf-8") as f:
        key = sorted(csv.DictReader(f), key=lambda r: r["photograph"])
    rows = [(r["photograph"], change(r["label"], i), "") for i, r in enumerate(key)]
    labels.write_table(folder / f"form-{expert}.csv", [("photograph", "class", "remark"), *rows])


def test_the_sample_hides_the_published_label_and_holds_equal_numbers_of_every_class(sample):
    key = pd.read_csv(sample / "key.csv", dtype=str)
    assert len(key) == 2 * 3 * 4 == key.sha256.nunique() == len(list((sample / "photographs").iterdir()))
    assert set(key.groupby(["collection", "label"]).size()) == {4}
    assert set(key.collection) == {"tanzania-2023", "tanzania-2025"} and not key.label.is_monotonic_increasing
    text = (sample / "form.csv").read_text()
    assert not any(word in text for word in (*CLASSES, "tanzania", *key.sha256, *key.group))
    for row in key.itertuples():
        path = sample / f"photographs/{row.photograph}.jpg"
        with Image.open(path) as image:
            assert image.size == (30, 40) and not image.getexif() and b"2023" not in path.read_bytes()
            assert abs(image.getpixel((5, 5))[0] - zlib.crc32(row.sha256.encode()) % 200) < 4


def test_the_agreement_of_the_experts(sample):
    swap = {"early_blight": "late_blight", "late_blight": "early_blight", "healthy": "healthy"}
    returned(sample, "a")
    returned(sample, "b", lambda label, i: swap[label] if i < 6 else label)
    returned(sample, "c", lambda label, i: "cannot tell" if i == 0 else label)
    found = labels.score(sample)
    assert found["experts"] == ["a", "b", "c"] and found["kappa"]["a and c"] > found["kappa"]["a and b"]
    for name in ("tanzania-2023", "tanzania-2025"):
        assert found[name]["agreement with the published labels"]["value"] == 1
    assert sum(found[n]["decided by a majority"] + found[n]["not decided"] for n in found if "tanz" in n) == 24
    returned(sample, "d", lambda label, i: "blight")
    with pytest.raises(SystemExit, match="permitted answer"):
        labels.score(sample)


def test_the_approved_review_holds_every_answer_and_passes_the_check_of_the_registry(sample):
    for expert in "abc":
        returned(sample, expert, lambda label, i, expert=expert: "other" if (i, expert) == (3, "c") else label)
    with pytest.raises(SystemExit):
        labels.main(["approve", str(sample), *manifest_of(sample.parent)])
    labels.main(["approve", str(sample), "--name", "A. Name", *manifest_of(sample.parent)])
    found, manifest = review.load(sample / "review.json"), sample.parent / "targets.csv"
    key = pd.read_csv(sample / "key.csv", dtype=str)
    assert found["approved_by"] == "A. Name" and set(found["experts"]["a"]) == set(key.sha256)
    assert sum(a != b for a, b in zip(found["experts"]["a"].values(), found["experts"]["c"].values(), strict=True)) == 1
    rules = {"experts": 3, "photographs": 4, "agreement": 0.5, "alpha": 0.1}
    checks = review.check(found, manifest, rules, labels.SEED)
    assert [c["passed"] for c in checks] == [True] * 3
    # four of twelve photographs were confirmed, and with six right ones this has the probability 15/495
    assert checks[0]["of"] == 12 and checks[0]["lower"] == round(7 / 12, 4)
    assert not any(c["passed"] for c in review.check(found, manifest, rules | {"agreement": 0.6}, labels.SEED))
    with pytest.raises(Refused, match="permitted answer"):
        review.check(found, manifest, rules | {"photographs": 7}, labels.SEED)
    with pytest.raises(Refused, match="permitted answer"):
        review.check(found, manifest, rules, "another seed")
    assert load_params(summarise.HOME / "params.yaml")["review"]["photographs"] == 40


def test_the_drawn_photographs_follow_from_the_seed_and_the_content():
    rows = [{"sha256": f"{i:064x}", "label": "healthy", "group": str(i // 3)} for i in range(60)]
    found = review.drawn(rows, 10, "seed")
    assert review.drawn(list(reversed(rows)), 10, "seed") == found and len(found) == 10
    assert review.drawn(rows, 10, "other") != found and len(review.drawn(rows, 99, "seed")) == 60
    times = np.zeros(60)
    for seed in range(2000):
        times[[int(r["sha256"], 16) for r in review.drawn(rows, 10, seed)]] += 1
    assert np.abs(times / 2000 - 1 / 6).max() < 0.04  # every photograph has the same chance


def test_kappa_agrees_with_scikit_learn():
    from sklearn.metrics import cohen_kappa_score

    rng = np.random.default_rng(0)
    a = rng.integers(0, 3, 200)
    b = np.where(rng.random(200) < 0.7, a, rng.integers(0, 3, 200))
    assert labels.kappa(a, b) == pytest.approx(cohen_kappa_score(a, b))


def test_global_properties_reveal_the_acquisition():
    """Classes that differ only in brightness are separated by the four properties, and equal classes are not."""
    rng, truth = np.random.default_rng(0), np.repeat([0, 1, 2], 100)

    class Stored:
        arrays = {"mobilenet/properties": np.exp(rng.normal(size=(300, 4)) + np.outer(truth, [2, 0, 0, 0]))}

        def rows(self, name):
            return slice(None)

        def set(self, name):
            return {"labels": truth, "groups": np.arange(300) // 2}

    found = summarise.acquisition(Stored())["test"]
    assert found["three classes"]["value"] > 0.75 and found["the two blights"]["value"] > 0.8
    Stored.arrays = {"mobilenet/properties": np.exp(rng.normal(size=(300, 4)))}
    assert summarise.acquisition(Stored())["test"]["three classes"]["value"] < 0.45
