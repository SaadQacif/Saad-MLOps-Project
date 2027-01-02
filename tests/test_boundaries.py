"""Values at the limits, and every decision computed a second time by a simpler program.

The functions of `bets`, `shift.review`, `shift.selective` and `shift.gate` decide about releases. The reference
programs here follow the formulas of docs/research/theory.md with loops and exact fractions, without NumPy and without
code of the package. The mutation tests of docs/research/verification.md show which changes of the code these tests
detect.
"""

import csv
import json
import math
from collections import Counter, defaultdict
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from test_gate import RULES, distribution, external, write_manifest

from potato_leaf import CLASSES, release
from potato_leaf.bets import BETS, POWERS, Watch, e_value, evidence_of_gain
from potato_leaf.config import load_params
from potato_leaf.predict import checksum
from potato_leaf.release import CONDITIONS, Refused
from potato_leaf.shift import review, selective
from potato_leaf.shift.gate import PARTITIONS, decide, easier, expected

WORDS = "Expected a list of numbers that are not below the largest loss."


def exact_evidence(gains, loss, shared=1):
    """The mean over the bets of the product of 1 + b gain / loss, in exact arithmetic up to the last root."""
    total = 0.0
    for bet in BETS:
        product = Fraction(1)
        for gain in gains:
            product *= 1 + Fraction(bet) * Fraction(gain) / Fraction(loss)
        # logarithms of the numerator and the denominator, which can be larger than a float
        total += math.exp((math.log(product.numerator) - math.log(product.denominator)) / shared)
    return total / len(BETS)


# Evidence -----------------------------------------------------------------------------------------


@settings(max_examples=200, deadline=None)
@given(st.lists(st.integers(-64, 64), min_size=1, max_size=40), st.integers(64, 200), st.integers(1, 3), st.randoms())
def test_evidence_agrees_with_exact_arithmetic_and_does_not_depend_on_order_or_scale(gains, loss, shared, order):
    gains = [g / 64 for g in gains]
    loss = loss / 64
    value = evidence_of_gain(gains, loss, shared)
    assert value == pytest.approx(exact_evidence(gains, loss, shared), rel=1e-12)
    mixed = list(gains)
    order.shuffle(mixed)
    assert evidence_of_gain(mixed, loss, shared) == pytest.approx(value, rel=1e-12)
    assert evidence_of_gain([8 * g for g in gains], 8 * loss, shared) == pytest.approx(value, rel=1e-12)
    assert evidence_of_gain([*gains, 0.0], loss, shared) == pytest.approx(value, rel=1e-12)
    better = [min(g + 1 / 64, 1.0) for g in gains]
    assert evidence_of_gain(better, loss, shared) >= value * (1 - 1e-12)


def test_evidence_at_the_limits_of_its_arguments():
    assert evidence_of_gain([1, 0, -1], 1) == evidence_of_gain([1.0, 0.0, -1.0], 1.0)
    assert evidence_of_gain([-0.5], 0.5) == pytest.approx(np.mean([1 - b for b in BETS]))
    assert evidence_of_gain([-0.5 * (1 + 1e-13)], 0.5) > 0  # a rounding error below the largest loss is permitted
    assert evidence_of_gain([1.0] * 10_000, 0.01) == pytest.approx(math.exp(700))  # and never infinity
    assert evidence_of_gain([-1.0] * 10_000, 1.0) == 0.0
    for gains, loss in (
        ([-0.5001], 0.5),
        ([0.1], 0.0),
        ([0.1], -1.0),
        ([], 1.0),
        ([[0.1]], 1.0),
        (0.1, 1.0),
        ([float("nan")], 1.0),
        ([float("inf")], 1.0),
        ([0.1, float("nan")], 1.0),
    ):
        with pytest.raises(ValueError, match=f"^{WORDS}$"):
            evidence_of_gain(gains, loss)
    with pytest.raises(ValueError, match="^At least one gain depends on itself.$"):
        evidence_of_gain([0.1], 1.0, shared=0)


def test_the_margin_of_a_difference_lies_inside_its_range():
    assert e_value([1, 0, 1], 0.5) == pytest.approx(exact_evidence([1.5, 0.5, 1.5], 0.5))
    assert e_value([0.25, -0.5], -0.25) == pytest.approx(exact_evidence([0.0, -0.75], 1.25))
    for margin in (-1, 1, 1.5, -1.5, float("nan")):
        with pytest.raises(ValueError, match="^The margin must lie between -1 and 1.$"):
            e_value([0.0], margin)
    for differences in ([1.0001], [-1.0001], [], [[0.0]], 0.0, [float("nan")]):
        with pytest.raises(ValueError, match="^Expected a list of numbers between -1 and 1.$"):
            e_value(differences)


def factor(p):
    return [power * p ** (power - 1) for power in POWERS]


def test_the_monitor_follows_its_formula_and_restarts():
    watch, money = Watch(40), [1.0] * len(POWERS)
    assert watch.level.shape == (1,)
    stream, alarms = np.random.default_rng(0).uniform(0.001, 0.4, 300), 0
    for p in [1, *stream]:
        money = [max(m, 1) * f for m, f in zip(money, factor(p), strict=True)]
        alarm = sum(money) / len(money) / 40 >= 1
        assert watch.add(p)[0] == alarm
        alarms += alarm
        money = [1.0] * len(POWERS) if alarm else money
        assert watch.level[0] == pytest.approx(sum(money) / len(money) / 40, rel=1e-12)
    assert alarms > 3


def test_an_alarm_is_raised_at_the_limit_itself():
    first = Watch(1e9)
    first.add(0.01)
    limit = float(first.money.mean())
    assert Watch(limit).add(0.01)[0] and not Watch(np.nextafter(limit, np.inf)).add(0.01)[0]


def test_a_batch_counts_as_one_step_with_the_mean_of_its_factors():
    for batch in ([0.5], [1, 1], [0.001, 0.9, 0.3]):
        watch = Watch(1000)
        watch.add_batch(batch)
        steps = [sum(factor(p)[k] for p in batch) / len(batch) for k in range(len(POWERS))]
        assert watch.money[:, 0] == pytest.approx(steps) and watch.money.shape == (len(POWERS), 1)
    for wrong in ([], [0.0], [1.0001], [0.5, float("nan")]):
        with pytest.raises(ValueError, match="^A p-value must be above 0 and at most 1.$"):
            Watch(1000).add_batch(wrong)


# Review of the labels -----------------------------------------------------------------------------


def exact_lower_share(confirmed, shown, size, alpha):
    """The smallest number K of confirmable photographs with P(at least `confirmed` of them in the sample) > alpha.

    A probability that equals alpha exactly, such as 1 / 20 for three of three photographs out of six, belongs to the
    safe side.
    """
    for k in range(size + 1):
        ways = sum(math.comb(k, i) * math.comb(size - k, shown - i) for i in range(confirmed, shown + 1))
        if Fraction(ways, math.comb(size, shown)) >= Fraction(str(alpha)):
            return k / size
    raise AssertionError


@settings(max_examples=150, deadline=None)
@given(st.data())
def test_the_limit_of_the_share_agrees_with_exact_counting(data):
    size = data.draw(st.integers(1, 30))
    shown = data.draw(st.integers(1, size))
    confirmed = data.draw(st.integers(0, shown))
    alpha = data.draw(st.sampled_from([0.5, 0.05, 0.025, 0.001]))
    assert review.lower_share(confirmed, shown, size, alpha) == exact_lower_share(confirmed, shown, size, alpha)


def test_impossible_counts_are_refused():
    for confirmed, shown, size in ((-1, 2, 3), (3, 2, 3), (1, 4, 3), (0, 0, 3)):
        with pytest.raises(ValueError, match="^Expected 0 <= confirmed <= shown <= size and at least one"):
            review.lower_share(confirmed, shown, size, 0.05)


@pytest.mark.parametrize(
    "votes, answer",
    [("aab", "a"), ("abb", "b"), ("abc", None), ("aabb", None), ("aabc", None), ("aaabb", "a"), ("aabcd", None)],
)
def test_a_majority_is_more_than_half(votes, answer):
    assert review.majority(list(votes)) == answer


@pytest.fixture
def two_farms(tmp_path):
    """Sixty photographs of each class on the farm `a` and thirty on the farm `b`, in the test partition."""
    path, rows = tmp_path / "new.csv", []
    for farm, number in (("a", 60), ("b", 30)):
        rows += [(f"{farm}{k}{c}", CLASSES[c], f"{farm}{k}{c}", "test", farm) for k in range(number) for c in range(3)]
    with open(path, "w", newline="", encoding="utf-8") as f:
        write = csv.writer(f)
        write.writerow(["sha256", "label", "group", "partition", "collection"])
        write.writerows([*rows, ("x", "healthy", "x", "calibration", "a")])
    return path, {r[0]: (r[4], r[1]) for r in rows}


REVIEW = {"experts": 3, "photographs": 40, "agreement": 0.8, "alpha": 0.05}


@pytest.mark.parametrize("attempt", [1, 2, 3])
def test_the_review_agrees_with_a_second_program(two_farms, attempt):
    """One expert is often wrong, and two agree on a wrong answer for a part of the photographs."""
    path, known = two_farms
    rng, experts = np.random.default_rng(attempt), {name: {} for name in ("A", "B", "C")}
    for name, (_, label) in known.items():
        other = CLASSES[(CLASSES.index(label) + 1) % 3]
        both = rng.random() < 0.05
        experts["A"][name] = other if both else label
        experts["B"][name] = other if both else label
        experts["C"][name] = "cannot tell" if rng.random() < 0.5 else label
    given = {"experts": experts, "approved_by": "P", "date": "2027-01-01", "manifest": checksum(path)}
    checks = review.check(given, path, REVIEW, "seed", attempt)

    order = lambda names: sorted(names, key=lambda n: review.place("seed", n))  # noqa: E731
    sets = defaultdict(list)
    for name, key in known.items():
        sets[key].append(name)
    assert [r["sha256"] for r in review.drawn(review.read(path)[:-1], 40, "seed")] == order(
        [n for names in sets.values() for n in order(names)[:40]]
    )
    for (farm, label), c in zip(sorted(sets), checks, strict=True):
        shown = order(sets[farm, label])[:40]
        votes = [Counter(e[n] for e in experts.values()).most_common(1)[0] for n in shown]
        confirmed = sum(answer == label and count >= 2 for answer, count in votes)
        lower = exact_lower_share(confirmed, len(shown), len(sets[farm, label]), 0.05 / attempt / (attempt + 1))
        assert c == {
            "check": f"published label confirmed, {label}, {farm}: above 80%",
            "value": round(confirmed / len(shown), 4),
            "photographs": {"a": 40, "b": 30}[farm],
            "of": {"a": 60, "b": 30}[farm],
            "lower": round(lower, 4),
            "passed": lower > 0.8,
        }


def test_a_share_at_the_limit_is_not_above_it(two_farms):
    """24 of 30 photographs are confirmed and all 30 were shown, so the share is known to be 80%."""
    path, known = two_farms
    wrong = [n for n, (farm, label) in known.items() if farm == "b" and label == "healthy"][:6]
    answers = {n: "other" if n in wrong else label for n, (_, label) in known.items()}
    given = {"experts": {k: answers for k in "ABC"}, "approved_by": "P", "date": "2027-01-01"}
    checks = review.check(given | {"manifest": checksum(path)}, path, REVIEW, "seed")
    assert [c["lower"] for c in checks if not c["passed"]] == [0.8]


def test_a_manifest_of_one_collection_may_leave_out_its_name(two_farms, tmp_path):
    path, known = two_farms
    rows = [r for r in review.read(path) if r["collection"] == "b"]
    with open(tmp_path / "one.csv", "w", newline="", encoding="utf-8") as f:
        write = csv.DictWriter(f, ("sha256", "label", "group", "partition"), extrasaction="ignore")
        write.writeheader()
        write.writerows(rows)
    given = {"experts": {k: {n: known[n][1] for n in known} for k in "ABC"}, "approved_by": "P", "date": "2027-01-01"}
    checks = review.check(given | {"manifest": checksum(tmp_path / "one.csv")}, tmp_path / "one.csv", REVIEW, "seed")
    assert [c["check"] for c in checks] == [f"published label confirmed, {c}: above 80%" for c in sorted(CLASSES)]


def test_a_class_without_photographs_is_named(two_farms, tmp_path):
    path, known = two_farms
    text = [line for line in path.read_text(encoding="utf-8").splitlines() if ",late_blight,b" not in line]
    (tmp_path / "less.csv").write_text("\n".join(text), encoding="utf-8")
    given = {"experts": {k: {} for k in "ABC"}, "approved_by": "P", "date": "2027-01-01"}
    given["manifest"] = checksum(tmp_path / "less.csv")
    with pytest.raises(Refused, match="^The test partition has no photograph of the class late_blight b.$"):
        review.check(given, tmp_path / "less.csv", REVIEW, "seed")


def test_the_stored_review_is_read_only_if_it_is_the_same(tmp_path):
    path = tmp_path / "review.json"
    path.write_text(json.dumps({"experts": {"É": {}}}), encoding="utf-8")
    assert review.load(path, checksum(path)) == review.load(path) == {"experts": {"É": {}}}
    with pytest.raises(Refused, match="^The stored review of the labels was changed.$"):
        review.load(path, "0" * 64)
    for content, reason in (
        ("{", "cannot be read"),
        ("[]", "does not hold the answers"),
        ('{"experts": []}', "does not hold the answers"),
    ):
        path.write_text(content, encoding="utf-8")
        with pytest.raises(Refused, match=reason):
            review.load(path)
    with pytest.raises(Refused, match="cannot be read"):
        review.load(tmp_path / "missing.json")


# Thresholds ---------------------------------------------------------------------------------------


def test_a_certificate_counts_the_answers_at_the_threshold():
    correct, score = [1, 0, 1, 1, 0], [0.5, 0.6, 0.7, 0.4, 0.3]
    assert selective.certificate(correct, score, 0.5, 0.1) == (3, 1, pytest.approx(0.9**3 + 3 * 0.1 * 0.9**2))
    assert selective.certificate(correct, score, 0.9, 0.1) == (0, 0, 1.0)


@pytest.mark.parametrize("seeds", [(0,), (3,), (0, 1), (2, 5, 7)])
@pytest.mark.parametrize("largest", [None, 4])
def test_the_certified_threshold_agrees_with_a_second_program(seeds, largest):
    rng = np.random.default_rng(1)
    groups = np.repeat(np.arange(1500), rng.integers(1, 5, 1500))
    score = rng.random(len(groups))
    correct = (rng.random(len(groups)) < 0.75 + 0.25 * score).astype(int)
    grid, alpha = np.linspace(0, 0.9, 19), 0.05
    draws = [selective.representatives(groups, largest, seed) for seed in seeds]
    assert len({tuple(d) for d in draws}) == len(seeds)
    found = None
    for t in sorted(grid, reverse=True):
        p = []
        for d in draws:
            rows = [i for i in d if score[i] >= t]
            errors = sum(not correct[i] for i in rows)
            p.append(sum(math.comb(len(rows), k) * 0.1**k * 0.9 ** (len(rows) - k) for k in range(errors + 1)))
        if (1 if len(seeds) == 1 else 2) * sum(p) / len(p) > alpha:
            break
        found = t
    assert found is not None
    assert selective.certified_threshold(correct, score, groups, grid, 0.1, alpha, largest, seeds) == found
    if seeds == (0,):
        assert selective.certified_threshold(correct, score, groups, grid, 0.1, alpha, largest) == found


def test_a_threshold_is_certified_if_its_evidence_or_p_value_equals_the_limit():
    """Theory: the certificate requires p <= alpha, and evidence of at least 1 / alpha."""
    correct, score, groups = np.ones(8, bool), np.ones(8), np.repeat(np.arange(4), 2)
    p = selective.certificate(correct[:4], score[:4], 1.0, 0.25)[2]
    assert p == pytest.approx(0.75**4, rel=1e-12)
    for alpha, found in ((p, 1.0), (np.nextafter(p, 0), None)):
        assert selective.certified_threshold(correct, score, groups, [1.0], 0.25, alpha) == found
    evidence = selective.evidence_of_risk(correct, score, groups, 1.0, 0.25, 2)
    assert evidence == pytest.approx(sum((1 + b / 3) ** 4 for b in BETS) / 3, rel=1e-12)
    alpha = next(a for a in (1 / evidence, np.nextafter(1 / evidence, 1)) if 1 / a <= evidence)
    assert selective.certified_by_sums(correct, score, groups, [1.0], 0.25, alpha, 2) == 1.0
    assert selective.certified_by_sums(correct, score, groups, [1.0], 0.25, alpha * (1 - 1e-12), 2) is None


@pytest.mark.parametrize("shared", [1, 2, 3])
def test_the_evidence_of_a_threshold_allows_for_groups_of_one_plant(shared):
    correct, score, groups = np.arange(60) % 9 != 0, np.linspace(0, 1, 60), np.arange(60) // 3
    gains = [sum((0.2 - (not correct[i])) for i in range(3 * g, 3 * g + 3) if score[i] >= 0.3) / 3 for g in range(20)]
    wanted = exact_evidence(gains, Fraction(0.8), shared)
    assert selective.evidence_of_risk(correct, score, groups, 0.3, 0.2, 3, shared) == pytest.approx(wanted, rel=1e-12)


def test_tied_scores_enter_the_curve_together():
    correct = [True, False, True, True, False, True]
    score = [0.5, 0.9, 0.5, 0.9, 0.1, 0.5]
    coverage, risk = selective.risk_coverage(correct, score)
    assert coverage.tolist() == [2 / 6, 5 / 6, 1.0] and risk.tolist() == [1 / 2, 1 / 5, 2 / 6]


def test_the_scores_of_an_answer_follow_their_definitions():
    p = [[0.7, 0.2, 0.1], [1.0, 0.0, 0.0], [0.25, 0.25, 0.5]]
    found = selective.confidence(p)
    assert found["maximum"].tolist() == [0.7, 1.0, 0.5]
    assert found["margin"] == pytest.approx([0.5, 1.0, 0.25])
    entropy = [-sum(v * math.log(v) for v in row if v) for row in p]
    assert -found["entropy"] == pytest.approx(entropy) and set(found) == {"maximum", "margin", "entropy"}


def test_the_distances_agree_with_their_formulas():
    """The mean cosine similarity of the five nearest rows, and the distance to the nearest class of Lee et al.

    NumPy sorts short rows completely when it selects the largest values, so the training set has 600 rows.
    """
    from sklearn.covariance import ledoit_wolf

    rng = np.random.default_rng(0)
    labels = rng.integers(0, 3, 600)
    x = rng.normal(size=(600, 6)) * np.linspace(0.5, 2, 6) + 3 * np.eye(3, 6)[labels] + 1
    new = rng.normal(size=(7, 6)) + 1
    found = selective.Distances.fit(x, labels).scores(new)
    means = [x[labels == c].mean(axis=0) for c in range(3)]
    inverse = np.linalg.inv(ledoit_wolf(np.stack([v - means[c] for v, c in zip(x, labels, strict=True)]))[0])
    for row, near, far in zip(new, found["neighbours"], found["mahalanobis"], strict=True):
        cosines = sorted(float(row @ v) / math.sqrt(float(row @ row) * float(v @ v)) for v in x)
        assert near == pytest.approx(np.mean(cosines[-5:]), rel=1e-9)
        assert far == pytest.approx(-min((row - m) @ inverse @ (row - m) for m in means), rel=1e-6)


def test_the_number_type_of_the_input_does_not_change_a_result():
    """Arrays of 16 bits and answers stored as 0 and 1 are converted before anything is computed."""
    rng = np.random.default_rng(3)
    gains = (rng.integers(-16, 17, 200) / 16).astype(np.float16)
    assert evidence_of_gain(gains, 1.0) == evidence_of_gain(gains.astype(float), 1.0)
    assert e_value(gains, 0.1) == e_value(gains.astype(float), 0.1)

    small = rng.random(50).astype(np.float16)
    watches = [Watch(1000) for _ in range(4)]
    for p in small:
        watches[0].add(p), watches[1].add(float(p))
    watches[2].add_batch(small), watches[3].add_batch(small.astype(float))
    assert watches[0].level == watches[1].level and watches[2].level == watches[3].level

    labels, x = np.repeat([0, 1, 2], 40), rng.normal(size=(120, 5)).astype(np.float16)
    fits = [selective.Distances.fit(v, labels).scores(v[:9]) for v in (x, x.astype(float))]
    p = rng.dirichlet(np.ones(3), 30).astype(np.float16)
    for found, exact in (fits, [selective.confidence(v) for v in (p, p.astype(float))]):
        assert all(np.array_equal(found[k], exact[k]) for k in exact)

    right, score, groups = rng.integers(0, 2, 300), rng.integers(0, 90, 300).astype(np.uint8), np.arange(300) // 2
    grid, exact = [10, 50, 80], (right == 1, score.astype(float))
    for one, two in zip(selective.risk_coverage(right, score), selective.risk_coverage(*exact), strict=True):
        assert np.array_equal(one, two)
    for function, rest in (
        (selective.certified_threshold, (groups, grid, 0.6, 0.05)),
        (selective.evidence_of_risk, (groups, 50, 0.6, 2)),
    ):
        assert function(right, score, *rest) == function(*exact, *rest)


# The decision about a release ---------------------------------------------------------------------


@pytest.mark.parametrize("name", [n for n in RULES if n != "timed"])
def test_a_limit_that_is_missing_or_undefined_counts_as_easier(name):
    """A record that does not state a limit cannot prove that the limit was respected."""
    harder = {k: v * (1.1 if k in ("coverage", "group") else 0.9) for k, v in RULES.items()}
    assert easier(RULES, RULES) == easier(harder, RULES) == [] and name in easier(RULES, harder)
    for changed in ({k: v for k, v in RULES.items() if k != name}, RULES | {name: float("nan")}):
        assert easier(changed, RULES) == [name]


@pytest.fixture(scope="module", params=["groups", "units and two collections"])
def field(request, tmp_path_factory):
    """Groups of one to four photographs, of which four form a unit in the second case."""
    wide, rng = request.param != "groups", np.random.default_rng(5)
    counts = {"selection": 80, "calibration": 1200, "test": 800}
    where = np.repeat(PARTITIONS, [counts[p] for p in PARTITIONS])
    groups = np.repeat(np.arange(len(where)), rng.integers(1, 5, len(where)))
    labels, more = groups % 3, {}
    if wide:
        units = groups // 4
        more = {"unit": [f"u{u}" for u in units], "collection": [("north", "south")[u % 2] for u in units]}
    path = tmp_path_factory.mktemp("field") / "new.csv"
    names = write_manifest(path, labels, groups, where[groups], **more)
    found = []
    for model, accuracy, seed in (("new", 0.96, 1), ("served", 0.88, 2)):
        draw = np.random.default_rng(seed)
        sure = draw.uniform(0.35, 1, len(labels))
        right = draw.random(len(labels)) < np.clip(accuracy + 0.2 * (sure - 0.7), 0, 1)
        evidence = external(path, names, distribution(labels, right, sure, draw), model)
        found.append(
            replace(evidence, familiarity=draw.choice([0.005, 0.01, 0.5, 1.0], len(labels), p=[0.1, 0.1, 0.4, 0.4]))
        )
    mixed = np.random.default_rng(9).permutation(len(labels))  # the evidence may list the photographs in any order
    found[0] = replace(
        found[0],
        photographs=names[mixed],
        probabilities=found[0].probabilities[mixed],
        familiarity=found[0].familiarity[mixed],
    )
    return path, found


def second_program(path, new, served, rules, proposal):
    """All criteria from the manifest and the evidence, with loops."""
    with open(path, encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["partition"] in PARTITIONS]
    wide = "unit" in rows[0]

    def measure(evidence):
        place, out = {n: i for i, n in enumerate(evidence.photographs)}, []
        for r in rows:
            p = [float(x) for x in evidence.probabilities[place[r["sha256"]]]]
            truth = CLASSES.index(r["label"])
            accepted = evidence.familiarity[place[r["sha256"]]] >= evidence.false_alarm
            out.append(
                {
                    "part": r["partition"],
                    "label": truth,
                    "unit": r["unit"] if wide else r["group"],
                    "farm": r.get("collection", ""),
                    "right": p.index(max(p)) == truth,
                    "brier": sum((x - (k == truth)) ** 2 for k, x in enumerate(p)) / 2,
                    "score": max(p) if accepted else -1.0,
                }
            )
        return out

    def evidence_of(photographs, gains, loss):
        sums = defaultdict(float)
        for r, gain in zip(photographs, gains, strict=True):
            sums[r["unit"]] += gain
        most = max(Counter(r["unit"] for r in photographs).values()) if wide else rules["group"]
        return exact_evidence([s / most for s in sums.values()], loss), len(sums)

    found, known = measure(new), [r for r in measure(new) if r["part"] == "calibration"]
    accepted = np.array([r["score"] for r in found if r["part"] == "selection" and r["score"] >= 0])
    threshold, risk = None, rules["risk"]
    for t in sorted(set(selective.thresholds(accepted)), reverse=True):
        gains = [(r["score"] >= t) * (risk - (not r["right"])) for r in known]
        if evidence_of(known, gains, 1 - risk)[0] < 1 / rules["alpha"]:
            break
        threshold = t
    for r, old in zip(found, measure(served) if served else found, strict=True):
        r["answered"] = threshold is not None and r["score"] >= threshold
        r["better"], r["closer"] = float(r["right"]) - old["right"], old["brier"] - r["brier"]
    checks, test = [], [r for r in found if r["part"] == "test"]
    farms = sorted({r["farm"] for r in test})

    def add(name, photographs, values, margin, loss, shown=None):
        shown = values if shown is None else shown
        evidence, number = evidence_of(photographs, [v + margin for v in values], loss)
        checks.append((name, sum(shown) / len(shown) if shown else None, len(photographs), number, evidence))

    def add_risk(name, photographs, most):
        gains = [r["answered"] * (most - (not r["right"])) for r in photographs]
        add(name, photographs, gains, 0, 1 - most, [not r["right"] for r in photographs if r["answered"]])

    for farm in farms:
        part, where = [r for r in test if r["farm"] == farm], f" ({farm})" if len(farms) > 1 else ""
        classes = [(name, [r for r in part if r["label"] == i]) for i, name in enumerate(CLASSES)]
        if served:
            add(f"external accuracy: higher{where}", part, [r["better"] for r in part], 0, 1)
            m = rules["class_loss"]
            for name, own in classes:
                title = f"external recall, {name}: loses less than 5 points{where}"
                add(title, own, [r["better"] for r in own], m, 1 - m)
            m = rules["brier_loss"]
            add(f"external Brier score: not worse{where}", part, [r["closer"] for r in part], m, 1 - m)
        add_risk(f"selective risk: at most 10%{where}", part, risk)
        for name, own in classes:
            add_risk(f"selective risk, {name}: at most 20%{where}", own, rules["class_risk"])
        least = rules["coverage"]
        add(f"coverage: at least 50%{where}", part, [float(r["answered"]) for r in part], -least, least)
    return threshold, checks, proposal * (proposal + 1) / rules["alpha"]


@pytest.mark.parametrize("proposal", [1, 3])
@pytest.mark.parametrize("against", [True, False])
@pytest.mark.parametrize("risk", [0.1, 0.002])
def test_the_decision_agrees_with_a_second_program(field, proposal, against, risk):
    """With the limit of 0.2% no threshold is certified, and the model answers nothing."""
    path, (new, served) = field
    rules = RULES | {"risk": risk}
    new, served = replace(new, rules=rules), replace(served, rules=rules) if against else None
    decision, threshold = decide(new, served, rules, path, proposal)
    expected_threshold, checks, needed = second_program(path, new, served, rules, proposal)
    assert threshold == expected_threshold and (threshold is None) == (risk == 0.002)
    assert len(decision.checks) == len(checks) + 2
    for check, (name, value, photographs, groups, evidence) in zip(decision.checks, checks, strict=False):
        assert check["check"] == name.replace("at most 10%", f"at most {risk:.0%}")
        assert check["value"] == (None if value is None else pytest.approx(value, abs=6e-5)), name
        assert (check["photographs"], check["groups"]) == (photographs, groups)
        assert check["evidence"] == pytest.approx(evidence, rel=6e-4), name
        assert check["passed"] == (evidence >= needed)
    assert decision.release == all(c["passed"] for c in decision.checks)


@settings(max_examples=25, deadline=None)
@given(st.integers(0, 2**32 - 1), st.integers(1, 4))
def test_the_decision_for_the_laboratory_agrees_with_a_second_program(seed, proposal):
    """Every quantity reaches its floor and loses less than permitted, and the mean accuracy increases."""
    rules, rng = load_params()["release"], np.random.default_rng(seed)
    labels = [0] * 90 + [1] * 70 + [2] * 38
    scores = [(8 - rng.binomial(8, share, (198, len(CONDITIONS)))) / 8 for share in rng.choice([0.0, 0.01, 0.06], 2)]
    new, old = (release.Evidence("r", "p", np.arange(198), np.array(labels), s) for s in scores)
    needed = Fraction(proposal * (proposal + 1) * max(1, proposal - 1)) / Fraction(str(rules["alpha"]))

    def quantities(rows):
        rows = [[Fraction(v) for v in row] for row in rows.tolist()]
        means = [sum(row) / len(row) for row in rows]
        found = {f"accuracy, {name}": [row[i] for row in rows] for i, name in enumerate(CONDITIONS)}
        found |= {
            f"recall, {c}": [m for m, y in zip(means, labels, strict=True) if y == i] for i, c in enumerate(CLASSES)
        }
        return found, means

    (values, means), (before, means_before) = map(quantities, scores)
    passed = []
    for name, rows in values.items():
        floor = Fraction(str(rules["floor"][name]))
        passed.append(exact_evidence([v - floor for v in rows], floor) >= needed)
    alone = list(passed)
    for name, rows in values.items():
        loss = Fraction(str(rules["loss"][name]))
        gains = [a - b + loss for a, b in zip(rows, before[name], strict=True)]
        passed.append(exact_evidence(gains, 1 - loss) >= needed)
    passed.append(exact_evidence([a - b for a, b in zip(means, means_before, strict=True)], 1) >= needed)
    for served, answers in ((None, alone), (old, passed)):
        decision = release.decide(new, served, rules, proposal)
        assert [c["passed"] for c in decision.checks] == answers and decision.release == all(answers)


def test_the_first_position_is_the_default(field):
    path, (new, _) = field
    assert decide(new, None, RULES, path) == decide(new, None, RULES, path, 1)


def test_cost_at_the_limit_passes_and_above_it_fails(field):
    path, (new, _) = field
    for latency, memory, passed in (
        (200, 1000, [True, True]),
        (200.1, 1000, [False, True]),
        (0.5, 1000.1, [True, False]),
    ):
        cost = {"latency_ms": latency, "memory_mb": memory}
        checks = decide(replace(new, cost=cost), None, RULES, path)[0].checks[-2:]
        assert [c["passed"] for c in checks] == passed and [c["limit"] for c in checks] == [200, 1000]


def test_evidence_that_equals_the_requirement_passes(field, monkeypatch):
    path, (new, _) = field
    for value, passed in ((40.0, True), (np.nextafter(40.0, 0), False)):
        monkeypatch.setattr("potato_leaf.shift.gate.evidence_of_gain", lambda *_, value=value: value)
        statistical = decide(new, None, RULES, path)[0].checks[:-2]
        assert [c["passed"] for c in statistical] == [passed] * len(statistical)


def test_rows_that_are_no_probabilities_are_refused(field):
    path, (new, _) = field
    n = len(new.photographs)
    for name, value, reason in (
        ("probabilities", new.probabilities[:-1], "has shapes"),
        ("probabilities", new.probabilities[:, :2], "has shapes"),
        ("familiarity", new.familiarity[:-1], "has shapes"),
        ("probabilities", new.probabilities * (1 + 3e-6), "not a probability distribution"),
        ("probabilities", np.where(np.arange(n)[:, None] == 0, np.nan, new.probabilities), "not a probability"),
        ("probabilities", np.where(np.arange(n)[:, None] == 0, [1.2, -0.1, -0.1], new.probabilities), "not a prob"),
        ("familiarity", np.zeros(n), ""),
        ("familiarity", np.full(n, 1.5), ""),
        ("familiarity", np.full(n, np.nan), ""),
        ("cost", {"latency_ms": 0.0, "memory_mb": 1.0}, ""),
        ("cost", {"latency_ms": float("nan"), "memory_mb": 1.0}, ""),
    ):
        with pytest.raises(Refused, match=reason or "."):
            replace(new, **{name: value})
    assert replace(new, cost={"latency_ms": 0.5, "memory_mb": 0.5}).cost["latency_ms"] == 0.5


def test_a_manifest_that_lists_nothing_or_a_photograph_twice_is_refused(field, tmp_path):
    lines = field[0].read_text(encoding="utf-8").splitlines()
    for content in (lines[:1], [*lines, lines[1]]):
        (tmp_path / "m.csv").write_text("\n".join(content), encoding="utf-8")
        with pytest.raises(Refused, match="^The manifest lists a photograph twice, or none.$"):
            expected(tmp_path / "m.csv")
