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


def test_watch_sees_a_change_and_starts_afresh():
    watch = Watch(10000)
    seen = [bool(watch.add(0.001)[0]) for _ in range(12)]
    assert seen.index(True) < 5
    assert sum(seen) >= 2
    for p in (0, -1, 1.5, np.nan):
        with pytest.raises(ValueError):
            watch.add(p)
