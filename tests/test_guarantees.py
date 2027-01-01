"""The statements of docs/research/theory.md on labels, dependence, shift and the life of a model, in the code itself.

A test here is a simulation or an exact calculation. It can refute a statement or its implementation, and it replaces
no proof. Every counterexample shows what happens without one of the conditions.
"""

from itertools import product
from math import comb

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.stats import binom, hypergeom

from potato_leaf.bets import POWERS, Watch, evidence_of_gain
from potato_leaf.novelty import simultaneous_bounds
from potato_leaf.shift.review import lower_share

# The review of the labels -------------------------------------------------------------------------


def needed(size, shown, limit, alpha):
    """The fewest confirmed photographs that the registry accepts."""
    return next((k for k in range(shown + 1) if lower_share(k, shown, size, alpha) > limit), shown + 1)


@given(st.integers(1, 60), st.data())
@settings(max_examples=60, deadline=None)
def test_the_limit_for_the_labels_is_exact_for_every_finite_population(size, data):
    """Proposition 15, by the sum over all samples. The bound on the error holds for every number of right labels."""
    shown, right = data.draw(st.integers(1, size)), data.draw(st.integers(0, size))
    alpha = data.draw(st.sampled_from([0.01, 0.05, 0.3, 0.7]))
    possible = range(max(0, shown + right - size), min(shown, right) + 1)
    error = sum(
        hypergeom.pmf(k, size, right, shown) for k in possible if lower_share(k, shown, size, alpha) > right / size
    )
    assert error <= alpha + 1e-9
    limits = [lower_share(k, shown, size, alpha) for k in range(shown + 1)]
    assert limits == sorted(limits) and all(k / size <= low <= 1 for k, low in enumerate(limits))


def test_a_complete_review_needs_no_statistics():
    assert all(lower_share(k, 30, 30, 0.05) == k / 30 for k in range(31))
    for wrong in ((3, 2, 10), (-1, 2, 10), (1, 11, 10), (0, 0, 10)):
        with pytest.raises(ValueError):
            lower_share(*wrong, 0.05)


def test_the_limit_for_the_labels_does_not_depend_on_dependence_between_photographs():
    """Labels that are right or wrong for whole plants, which are photographed up to five times."""
    rng, size = np.random.default_rng(0), 200
    plants = np.repeat(np.arange(size), rng.integers(1, 6, size))[:size]
    right = (rng.random(size) < 0.8)[plants]
    share, accepted = right.mean(), 0
    for _ in range(4000):
        accepted += lower_share(int(rng.choice(right, 40, replace=False).sum()), 40, size, 0.05) > share
    assert accepted / 4000 < 0.06


def test_a_pooled_sample_hides_the_bad_labels_of_one_collection():
    size, shown, limit = 214, 40, 0.8
    bad = round(0.7 * size)
    pooled = needed(2 * size, 2 * shown, limit, 0.05)
    accepted = sum(hypergeom.pmf(k, size, bad, shown) for k in range(shown + 1) if shown + k >= pooled)
    alone = hypergeom.sf(needed(size, shown, limit, 0.05) - 1, size, bad, shown)
    assert accepted == pytest.approx(0.29, abs=0.005) and alone < 0.0003


def successes(shares, drawn):
    """The distribution of the number of confirmed photographs: one random photograph of `drawn` random groups."""
    table = np.zeros((drawn + 1, drawn + 1))  # groups drawn so far, confirmed so far
    table[0, 0] = 1
    for share in shares:
        step = np.zeros_like(table)
        step[1:, :] += table[:-1, :] * (1 - share)
        step[1:, 1:] += table[:-1, :-1] * share
        table = table + step
    return table[drawn] / comb(len(shares), drawn)


@given(st.lists(st.floats(0, 1), min_size=3, max_size=14), st.data())
@settings(max_examples=200, deadline=None)
def test_the_binomial_limit_holds_for_one_photograph_of_each_drawn_group(shares, data):
    """Proposition 16, with the exact distribution. The groups can have any shares of right labels."""
    drawn = data.draw(st.integers(2, len(shares)))
    alpha = data.draw(st.sampled_from([0.01, 0.05, 0.2, 0.249]))
    found, mean = successes(shares, drawn), np.mean(shares)
    assert found.sum() == pytest.approx(1) and found @ np.arange(drawn + 1) == pytest.approx(drawn * mean)
    for limit in {max(mean, 1 / drawn + 1e-9), 0.8} if mean <= 0.8 else {mean}:
        if limit < 1:
            accepted = [k for k in range(drawn + 1) if binom.sf(k - 1, drawn, limit) <= alpha]
            assert found[accepted].sum() <= alpha + 1e-9


def test_other_ways_to_count_the_sample_exceed_the_level():
    """Three counterexamples: groups as if they were photographs, photographs as if independent, and a chosen sample."""
    groups, shown, limit = 70, 40, 0.8
    found = successes([limit] * groups, shown)  # in every group, four of five labels are right
    assert found[needed(groups, shown, limit, 0.05) :].sum() == pytest.approx(0.076, abs=0.001)

    enough = next(k for k in range(41) if binom.sf(k - 1, 40, limit) <= 0.05)
    eight = hypergeom.sf(np.ceil(enough / 5) - 1, groups, round(limit * groups), 8)  # each with five photographs
    assert eight == pytest.approx(0.15, abs=0.001)

    right = np.arange(214) < 0.3 * 214  # the investigator shows forty photographs with right labels
    assert lower_share(int(right[:40].sum()), 40, 214, 0.05) > limit > right.mean()


def test_a_bound_for_strata_requires_more_than_the_exact_test():
    margin = np.sqrt(np.log(1 / 0.05) / (2 * 40))
    assert margin == pytest.approx(0.194, abs=0.0005) and 39 / 40 - margin < 0.8 < 1 - margin
    assert needed(214, 40, 0.8, 0.05) == needed(214, 40, 0.8, 0.025) == 37


# Dependence and shift -----------------------------------------------------------------------------


def test_the_root_of_the_evidence_is_valid_for_groups_that_show_the_same_plant():
    """Proposition 12, by the sum over all outcomes of eight plants with two equal groups each."""
    wrong, alone, pairs = 0.2, 0.0, 0.0
    for outcome in product((0, 1), repeat=8):
        probability = wrong ** sum(outcome) * (1 - wrong) ** (8 - sum(outcome))
        gains = np.repeat(wrong - np.array(outcome, dtype=float), 2)
        alone += probability * evidence_of_gain(gains, 1 - wrong)
        pairs += probability * evidence_of_gain(gains, 1 - wrong, shared=2)
    assert pairs == pytest.approx(1) and alone > 1.3  # the product over dependent groups is no e-value
    with pytest.raises(ValueError):
        evidence_of_gain([0.1], 1, shared=0)


@given(st.lists(st.floats(-1, 1), min_size=1, max_size=30), st.integers(1, 5))
@settings(max_examples=100, deadline=None)
def test_repeating_every_group_changes_nothing_if_the_repetition_is_declared(gains, times):
    once = evidence_of_gain(gains, 1)
    assert evidence_of_gain(np.repeat(gains, times), 1, shared=times) == pytest.approx(once, rel=1e-9)


@given(st.integers(0, 2**32 - 1))
@settings(max_examples=200, deadline=None)
def test_a_certificate_loses_at_most_the_size_of_a_shift_over_the_coverage(seed):
    """Proposition 13 on random distributions over the three cases: no answer, right answer and wrong answer."""
    rng = np.random.default_rng(seed)
    before, after = rng.dirichlet(np.ones(3) * rng.choice([0.3, 1, 5]), 2)
    distance, coverage = np.abs(before - after).sum() / 2, before[1:].sum()
    risk, later = before[2] / coverage, after[2] / after[1:].sum()
    assert later <= risk + distance / coverage + 1e-9
    moved = min(distance, before[1])  # right answers whose label changes
    assert (before[2] + moved) / coverage == pytest.approx(risk + moved / coverage)


def test_the_risk_for_other_class_proportions_is_an_average_of_the_risks_of_the_classes():
    answered, wrong = np.array([0.7, 0.6, 0.1]), np.array([0.05, 0.03, 1.0])
    for share in np.random.default_rng(0).dirichlet(np.ones(3), 200):
        risk = (share * answered * wrong).sum() / (share * answered).sum()
        assert wrong.min() <= risk <= wrong.max()
    equal = (answered * wrong).sum() / answered.sum()
    assert equal < 0.12  # although every answer for the third class is wrong


# The monitor --------------------------------------------------------------------------------------


def test_photographs_that_arrive_together_count_as_one_observation():
    """Proposition 14: ten equal photographs of each plant. One by one they cause alarms, as one batch they do not."""
    rng, single, batch = np.random.default_rng(0), 0, 0
    for _ in range(60):
        one, together = Watch(200), Watch(200)
        for p in rng.random(60):
            single += any([one.add(p)[0] for _ in range(10)])
            batch += bool(together.add_batch([p] * 10)[0])
    assert batch <= 60 * 60 / 200 < single
    a, b = Watch(50), Watch(50)
    for p in rng.random(500):
        assert a.add(p)[0] == b.add_batch([p])[0]
    with pytest.raises(ValueError):
        a.add_batch([])


def alarms(calibration, limit, images, runs, corrected, seed=0):
    """Share of the deployments with a false alarm, each with its own calibration leaves."""
    rng, powers = np.random.default_rng(seed), np.array(POWERS)[:, None]
    scores = rng.random((runs, calibration))
    values = (np.arange(calibration + 1) + 1) / (calibration + 1)
    if corrected:
        values = np.append(simultaneous_bounds(calibration, 0.95), 1.0)
    money, found = np.ones((2, runs)), np.zeros(runs, dtype=bool)
    for _ in range(images):
        p = values[(scores >= rng.random(runs)[:, None]).sum(axis=1)]
        money = np.maximum(money, 1) * powers * p ** (powers - 1)
        found |= money.mean(axis=0) >= limit
    return found.mean()


def test_the_uncertainty_of_the_calibration_cannot_be_left_out():
    """Theorem 5: with marginal p-values, more than n / c of the deployments have a false alarm."""
    setting = {"calibration": 20, "limit": 100_000, "images": 1000, "runs": 3000}
    assert alarms(**setting, corrected=False) > 0.04 > 4 * 1000 / 100_000 - 1e-9
    assert alarms(**setting, corrected=True) <= 1000 / 100_000 + 0.05


def test_an_unlimited_operation_ends_with_a_false_alarm():
    """Proposition 17: the smallest p-value of the service raises an alarm after nine photographs, from any state."""
    smallest = simultaneous_bounds(269, 0.95)[0]
    factors = [k * smallest ** (k - 1) for k in POWERS]
    assert factors == pytest.approx([3.27, 1.70], abs=0.005)
    watch = Watch(10_000)
    watch.money[:] = 1e-9
    assert [bool(watch.add(smallest)[0]) for _ in range(9)] == [False] * 8 + [True]
    drift = [np.log(k) + 1 - k for k in POWERS]  # of the logarithm, for uniform p-values
    assert drift == pytest.approx([-0.19, -0.02], abs=0.005)
