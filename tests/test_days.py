"""Dependence between photographs of the same day, and the test that uses the sums over groups."""

import numpy as np
import pytest

from potato_leaf.shift import days, selective
from potato_leaf.shift.metrics import class_means

HEALTHY = 2


def season(rng, spread, groups=12, size=3):
    """Right answers on nine days. Each day has its own error rate, with the standard deviation `spread` between the days."""
    rows = []
    for day in range(9):
        rate = np.clip(0.3 + spread * rng.normal(), 0, 1)
        for label in (0, 1) if day < 3 else (HEALTHY,):
            for group in range(groups):
                wrong = rng.random(size) < rate
                rows += [(not w, label, f"{day} {label} {group}", f"2023-01-{day + 10}") for w in wrong]
    right, labels, names, dates = (np.array(column) for column in zip(*rows, strict=True))
    return right.astype(float), labels, names, dates


def test_differences_between_days_are_found_and_equal_days_are_not():
    rng = np.random.default_rng(0)
    equal = [days.homogeneity(*season(rng, 0.0), count=200) for _ in range(120)]
    assert np.mean(np.array(equal) <= 0.1) <= 0.19  # a valid test, with the error of 120 repetitions
    assert days.homogeneity(*season(rng, 0.3), count=200) < 0.02


def test_the_interval_with_days_as_units_covers_the_mean_over_days():
    """With an effect of each day, intervals from groups are too short, and the ones from days nearly hold their level."""
    rng, covered = np.random.default_rng(1), {"groups": 0, "days": 0}
    for _ in range(600):
        values, labels, groups, dates = season(rng, 0.1)
        found = days.day_interval(values, labels, dates, HEALTHY)
        covered["days"] += found["low"] <= 0.7 <= found["high"]
        half = 1.96 * np.sqrt(days._group_variance(values, labels, groups))
        covered["groups"] += abs(found["value"] - 0.7) <= half
    assert covered["days"] / 600 > 0.91 and covered["groups"] / 600 < 0.75


def test_the_standard_errors_follow_their_definition():
    values, labels, groups, dates = season(np.random.default_rng(2), 0.1)
    found = days.accuracy(values, labels, groups, dates, HEALTHY)
    means, parts = [values[labels == c].mean() for c in range(3)], []
    for members in (sorted(set(dates[labels != HEALTHY])), sorted(set(dates[labels == HEALTHY]))):
        sums = [
            sum((values[i] - means[labels[i]]) / np.sum(labels == labels[i]) / 3 for i in np.flatnonzero(dates == day))
            for day in members
        ]
        parts.append(len(sums) / (len(sums) - 1) * np.square(sums).sum())
    assert found["days as units"]["standard_error"] == pytest.approx(np.sqrt(sum(parts)))
    assert found["days as units"]["degrees"] == pytest.approx(sum(parts) ** 2 / (parts[0] ** 2 / 2 + parts[1] ** 2 / 5))
    day = dates[0]
    assert found["without each day"][day] == pytest.approx(class_means(values[dates != day], labels[dates != day]))
    cell = found["by class and day"][0][day]
    assert (cell["photographs"], cell["groups"]) == (36, 12)
    assert cell["value"] == pytest.approx(values[(dates == day) & (labels == 0)].mean())
    both = found["days and groups resampled"]
    assert both["low"] < found["groups as units"]["value"] < both["high"]


def test_the_exchange_of_days_is_exact():
    """All 512 assignments of the signs are counted. A difference with the same sign on every day has two of them."""
    _, labels, _, dates = season(np.random.default_rng(3), 0.0)
    found = days.exchange_by_day(np.full(len(labels), 0.1), labels, dates)
    assert found == {"p": 2 / 512, "smallest_p": 2 / 512, "days": 9}
    values = np.where(np.isin(dates, sorted(set(dates))[3:]), 0.1, 0.0)  # a difference on the six healthy days only
    assert days.exchange_by_day(values, labels, dates)["p"] == 2 / 64


def test_a_threshold_does_not_use_the_day_on_which_it_is_judged():
    rng = np.random.default_rng(4)

    def part(groups):
        values, _, names, dates = season(rng, 0.0, groups)
        score = np.clip(0.55 + 0.4 * values + rng.normal(0, 0.02, len(values)), 0, 1)
        return {"right": values > 0, "score": score, "groups": names, "days": dates}

    calibration, test, selection = part(20), part(10), part(5)
    found = days.transferred(calibration, test, selection, 0.2, 0.05, 3)
    day = sorted(set(test["days"]))[0]
    worse = calibration | {"right": calibration["right"] & (calibration["days"] != day)}
    again = days.transferred(worse, test, selection, 0.2, 0.05, 3)
    for title, entry in found.items():
        assert entry["days"][day] == again[title]["days"][day]
        assert entry["days"] != again[title]["days"]
        assert entry["risk"] < 0.2 and entry["coverage"] > 0.5


def test_the_number_of_days_that_a_statement_about_other_days_needs():
    assert [days.days_needed(r) for r in (0.05, 0.1, 0.2)] == [59, 29, 14]
    assert days.smallest_limit(3) == pytest.approx(0.632, abs=5e-4)
    for m in (3, 9, 14):
        assert (1 - days.smallest_limit(m)) ** m == pytest.approx(0.05)


# The test for sums over groups --------------------------------------------------------------------


def answers(rng, rates, sizes):
    """Every group is wrong on a part of its photographs, and the parts vary between the groups."""
    groups = np.repeat(np.arange(len(sizes)), sizes)
    together = rng.random(len(sizes)) < 0.5  # half of the groups are wrong on all of their photographs or on none
    single = rng.random(len(groups)) < rates[groups]
    whole = (rng.random(len(sizes)) < rates)[groups]
    return groups, ~np.where(together[groups], whole, single)


def test_the_certificate_from_sums_holds_for_fixed_strata_and_groups_of_any_size():
    """The groups differ in size and in error rate, and the photographs have an error rate of exactly the limit."""
    rng, sizes = np.random.default_rng(5), np.tile([1, 2, 5, 5], 30)
    rates = np.tile([0.02, 0.1, 0.1, 0.35], 30)
    rates = rates * 0.2 / ((rates * sizes).sum() / sizes.sum())
    false = clear = 0
    for _ in range(500):
        groups, right = answers(rng, rates, sizes)
        false += selective.certified_by_sums(right, np.ones(len(groups)), groups, [0.5], 0.2, 0.05, 5) is not None
        groups, right = answers(rng, rates / 10, sizes)
        clear += selective.certified_by_sums(right, np.ones(len(groups)), groups, [0.5], 0.2, 0.05, 5) is not None
    assert false / 500 <= 0.05 and clear / 500 > 0.95


def test_the_search_stops_at_the_first_threshold_without_enough_evidence():
    groups = np.arange(300)
    score = np.linspace(0, 1, 300)
    right = score > 0.5  # every answer below one half is wrong
    found = selective.certified_by_sums(right, score, groups, [0.9, 0.6, 0.2, 0.95], 0.2, 0.05, 1)
    assert found is None  # fewer than 20 answers at the strictest threshold cannot give enough evidence
    assert selective.certified_by_sums(right, score, groups, [0.7, 0.6, 0.2], 0.2, 0.05, 1) == 0.6
    with pytest.raises(ValueError, match="more than 1"):
        selective.evidence_of_risk(right, score, groups // 2, 0.5, 0.2, 1)
