"""Dependence between photographs of the same day, and what remains of the results if a day is the unit.

The groups of one day share the farm, the weather, the light and the telephone. The intervals of the study treat them
as independent, which describes the days that were sampled. The functions here ask how the results vary between these
days, and how wide an interval becomes that also refers to other days. Section 6 of docs/research/theory.md separates
the two statements.

The two blights were photographed on the same days and the healthy leaves on others. The days of the blights and the
days of the healthy leaves are therefore two strata.
"""

from itertools import product

import numpy as np

from .metrics import class_means, interval
from .selective import certified_by_sums, certified_threshold, thresholds


def strata(labels, days, healthy):
    """The days on which diseased leaves were photographed, and the ones on which healthy leaves were."""
    return [np.unique(days[labels != healthy]), np.unique(days[labels == healthy])]


def shares(labels):
    """The weight of every photograph in the mean over the classes."""
    return 1 / (np.bincount(labels)[labels] * len(np.unique(labels)))


def homogeneity(values, labels, groups, days, count=10_000, seed=0):
    """p-value of the hypothesis that the groups of one class are exchangeable between its days.

    The statistic is the variation of the daily means around the mean of the class, weighted by the number of
    photographs. The groups of each class are permuted among its days, and each day keeps its number of groups.
    """
    rng, observed, permuted = np.random.default_rng(seed), 0.0, np.zeros(count)
    for c in np.unique(labels):
        rows = labels == c
        _, first, group = np.unique(groups[rows], return_index=True, return_inverse=True)
        day = np.unique(days[rows][first], return_inverse=True)[1]
        size, total = np.bincount(group).astype(float), np.bincount(group, values[rows])
        mean, number = total.sum() / size.sum(), day.max() + 1

        def variation(order, day=day, size=size, total=total, mean=mean, number=number):
            sizes, totals = np.bincount(order, size, number), np.bincount(order, total, number)
            return float((sizes * (totals / sizes - mean) ** 2).sum())

        observed += variation(day)
        permuted += [variation(rng.permutation(day)) for _ in range(count)]
    return float((1 + np.sum(permuted >= observed - 1e-12)) / (1 + count))


def by_day(values, labels, groups, days):
    """Photographs, groups and mean for every class on every day."""
    found = {}
    for c in np.unique(labels):
        for day in np.unique(days[labels == c]):
            rows = (labels == c) & (days == day)
            found.setdefault(int(c), {})[str(day)] = {
                "photographs": int(rows.sum()),
                "groups": len(np.unique(groups[rows])),
                "value": float(values[rows].mean()),
            }
    return found


def day_interval(values, labels, days, healthy, level=0.95):
    """Mean over the classes with an interval whose unit is the day.

    The variance is the one of ratio estimates from a stratified sample of days, and the degrees of freedom follow
    Satterthwaite. Few days give few degrees of freedom, and the interval is then wide for this reason alone.
    """
    from scipy.stats import t

    value, weight = class_means(values, labels), shares(labels)
    means = np.bincount(labels, values) / np.bincount(labels)
    influence, parts = weight * (values - means[labels]), []
    for rows in (labels != healthy, labels == healthy):
        sums = np.bincount(np.unique(days[rows], return_inverse=True)[1], influence[rows])
        m = len(sums)
        parts.append((m / (m - 1) * float(sums @ sums), m - 1))
    variance = sum(v for v, _ in parts)
    if variance == 0:
        return {"value": value, "low": value, "high": value, "standard_error": 0.0, "degrees": None}
    degrees = variance**2 / sum(v**2 / f for v, f in parts)
    half = float(t.ppf((1 + level) / 2, degrees) * np.sqrt(variance))
    return {
        "value": value,
        "low": value - half,
        "high": value + half,
        "standard_error": float(np.sqrt(variance)),
        "degrees": float(degrees),
    }


def nested(values, labels, groups, days, healthy, count=2000, seed=0):
    """Percentile interval from a resampling of days and then of the groups within each class and drawn day."""
    rng = np.random.default_rng(seed)
    _, first, index = np.unique(groups, return_index=True, return_inverse=True)
    size, total = np.bincount(index).astype(float), np.bincount(index, values)
    label, day, found = labels[first], days[first], np.empty(count)
    cells = {(c, d): np.flatnonzero((label == c) & (day == d)) for c in np.unique(label) for d in np.unique(day)}
    for b in range(count):
        sums = np.zeros((2, labels.max() + 1))
        for known, classes in zip(strata(labels, days, healthy), (None, [healthy]), strict=True):
            for d in rng.choice(known, len(known)):
                for c in classes or [c for c in np.unique(label) if c != healthy]:
                    members = cells[c, d]
                    if len(members):
                        drawn = rng.choice(members, len(members))
                        sums[0, c] += total[drawn].sum()
                        sums[1, c] += size[drawn].sum()
        found[b] = (sums[0] / sums[1])[np.unique(labels)].mean()
    return {"low": float(np.quantile(found, 0.025)), "high": float(np.quantile(found, 0.975))}


def exchange_by_day(difference, labels, days):
    """Exact p-value from exchanging two methods on whole days, and the smallest value that so few days permit."""
    parts = np.bincount(np.unique(days, return_inverse=True)[1], difference * shares(labels))
    signs = np.array(list(product((-1.0, 1.0), repeat=len(parts))))
    larger = np.abs(signs @ parts) >= abs(parts.sum()) - 1e-12
    return {"p": float(larger.mean()), "smallest_p": 2.0 ** (1 - len(parts)), "days": len(parts)}


def without_each_day(values, labels, days):
    """The mean over the classes after the removal of each day."""
    return {str(d): class_means(values[days != d], labels[days != d]) for d in np.unique(days)}


def accuracy(values, labels, groups, days, healthy):
    """One method, or the difference between two, with the group and with the day as the unit."""
    values = np.asarray(values, dtype=float)
    unit_group, unit_day = interval(values, labels, groups), day_interval(values, labels, days, healthy)
    spread = np.sqrt(_group_variance(values, labels, groups))
    return {
        "groups as units": unit_group,
        "days as units": unit_day,
        "days and groups resampled": nested(values, labels, groups, days, healthy),
        "ratio of the standard errors": float(unit_day["standard_error"] / spread) if spread else None,
        "homogeneity of the days": homogeneity(values, labels, groups, days),
        "by class and day": by_day(values, labels, groups, days),
        "without each day": without_each_day(values, labels, days),
    }


def _group_variance(values, labels, groups):
    """The variance with the group as the unit, computed like the one of `day_interval`."""
    means = np.bincount(labels, values) / np.bincount(labels)
    influence, variance = shares(labels) * (values - means[labels]), 0.0
    for c in np.unique(labels):
        sums = np.bincount(np.unique(groups[labels == c], return_inverse=True)[1], influence[labels == c])
        variance += len(sums) / (len(sums) - 1) * float(sums @ sums)
    return variance


def transferred(calibration, test, selection, risk, alpha, largest):
    """Certify a threshold without the photographs of one day, and apply it to the test photographs of this day.

    Each argument holds `right`, `score`, `groups` and `days`. Every test photograph is judged by the threshold that
    was found without its day, for the two certificates of the study.
    """
    found = {}
    for title in ("one photograph of each group", "sums over groups"):
        answered, days = np.zeros(len(test["right"]), bool), {}
        for day in np.unique(test["days"]):
            rows, chosen = calibration["days"] != day, selection["days"] != day
            known = (calibration[k][rows] for k in ("right", "score", "groups"))
            grid = thresholds(selection["score"][chosen])
            if title == "sums over groups":
                threshold = certified_by_sums(*known, grid, risk, alpha, largest)
            else:
                threshold = certified_threshold(*known, grid, risk, alpha)
            here = test["days"] == day
            if threshold is not None:
                answered[here] = test["score"][here] >= threshold
            wrong = (~test["right"])[here & answered]
            days[str(day)] = {
                "threshold": threshold,
                "photographs": int(here.sum()),
                "coverage": float(answered[here].mean()),
                "risk": float(wrong.mean()) if len(wrong) else None,
            }
        wrong = (~test["right"])[answered]
        found[title] = {
            "coverage": float(answered.mean()),
            "risk": float(wrong.mean()) if len(wrong) else None,
            "days": days,
        }
    return found


def days_needed(risk, alpha=0.05):
    """The smallest number of days that can support a limit for the risk on other days, without a single error."""
    return int(np.ceil(np.log(alpha) / np.log(1 - risk)))


def smallest_limit(days, alpha=0.05):
    """The smallest risk on other days that so many days without an error can exclude."""
    return float(1 - alpha ** (1 / days))
