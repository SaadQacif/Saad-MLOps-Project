"""The guarantees that release decisions and the monitor rest on."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from potato_leaf.bets import BETS, POWERS, Watch, e_value


@settings(max_examples=200, deadline=None)
@given(
    values=st.lists(st.floats(-1, 1), min_size=2, max_size=4),
    shares=st.lists(st.floats(0.01, 1), min_size=4, max_size=4),
    margin=st.floats(-0.9, 0.9),
)
def test_expected_evidence_is_at_most_one_when_the_hypothesis_holds(values, shares, margin):
    """Exact expectation over all samples of size 5 from a distribution whose mean is at most -margin."""
    x, p = np.array(values), np.array(shares[: len(values)])
    p /= p.sum()
    x = np.clip(x - max(0.0, x @ p + margin), -1, 1)
    if x @ p > -margin + 1e-12:
        return  # clipping at -1 kept the mean above the limit
    expected = np.mean([np.sum(p * (1 + bet / (1 - margin) * (x + margin))) ** 5 for bet in BETS])
    assert expected <= 1 + 1e-9


def test_evidence_matches_its_definition():
    x, margin = np.array([0.5, -0.25, 0.0, 1.0]), 0.1
    direct = np.mean([np.prod(1 + bet / 0.9 * (x + margin)) for bet in BETS])
    assert e_value(x, margin) == pytest.approx(direct)
    assert e_value(np.zeros(100)) == 1


@pytest.mark.parametrize("bad", [[], [np.nan, 0.1], [1.2], [[0.1, 0.2]]])
def test_evidence_refuses_values_it_cannot_judge(bad):
    with pytest.raises(ValueError):
        e_value(bad)


def test_38_leaves_cannot_show_a_loss_below_7_6_points():
    """Even the boldest bet on 38 leaves without a single error stays below 20 for a smaller margin."""

    def boldest(margin):
        return (1 + margin / (1 - margin)) ** 38

    assert boldest(0.075) < 20 < boldest(0.077)


def test_bets_on_p_values_are_fair():
    u = (np.arange(10**6) + 0.5) / 10**6
    for power in POWERS:
        assert np.mean(power * u ** (power - 1)) == pytest.approx(1, abs=2e-3)


def test_watch_keeps_its_distance_between_false_alarms():
    rng = np.random.default_rng(0)
    watch, alarms = Watch(200, streams=2000), 0
    for _ in range(1000):
        alarms += watch.add(1 - rng.random(2000)).sum()
    assert 2000 * 1000 / alarms > 200


def first_alarms(replicas, repeats=1, restart=0.01, systems=3000, length=300, limit=100):
    """Images of a whole system until the first false alarm of any replica, for systems with replicas that restart.

    Every image goes to a random replica. With `repeats`, the same plant appears in several images in a row.
    """
    rng = np.random.default_rng(replicas)
    watch, first = Watch(limit, streams=systems * replicas), np.full(systems, np.inf)
    for t in range(length):
        if t % repeats == 0:
            p, place = 1 - rng.random(systems), rng.integers(replicas, size=systems)
        chosen = np.zeros((systems, replicas), bool)
        chosen[np.arange(systems), place] = True
        before = watch.money.copy()
        alarm = watch.add(np.repeat(p, replicas)) & chosen.ravel()
        watch.money[:, ~chosen.ravel()] = before[:, ~chosen.ravel()]
        first[alarm.reshape(systems, replicas).any(axis=1) & np.isinf(first)] = t + 1
        watch.money[:, rng.random(systems * replicas) < restart] = 1
    return first


@pytest.mark.parametrize("replicas", [1, 5])
def test_false_alarms_of_all_replicas_together_respect_the_bound_of_the_system(replicas):
    """P(first alarm within n images of the system) <= n / limit, although every replica can raise an alarm."""
    first = first_alarms(replicas)
    for n in (10, 30, 60, 100):
        assert np.mean(first <= n) <= n / 100
    assert np.minimum(first, 300).mean() >= 100


def test_repeated_images_of_one_plant_break_the_bound():
    """The assumption of independent images is necessary. Twenty images of each plant give early false alarms."""
    assert np.mean(first_alarms(2, repeats=20, limit=1000) <= 20) > 2 * 20 / 1000


def test_watch_sees_a_change_and_starts_afresh():
    watch = Watch(10000)
    seen = [bool(watch.add(0.001)[0]) for _ in range(12)]
    assert seen.index(True) < 5
    assert sum(seen) >= 2
    for p in (0, -1, 1.5, np.nan):
        with pytest.raises(ValueError):
            watch.add(p)
