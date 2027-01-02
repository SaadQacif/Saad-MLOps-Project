"""The plan for a prospective validation, the checks of its manifest, and the distance between the partitions."""

import hashlib
import io
import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image, ImageDraw

from potato_leaf import CLASSES
from potato_leaf.bets import evidence_of_gain
from potato_leaf.config import ROOT, load_params
from potato_leaf.shift import audit, neighbours, prospective
from potato_leaf.shift.gate import PARTITIONS, expected

RULES = load_params(ROOT / "research/params.yaml")["promotion"]

# Sample size --------------------------------------------------------------------------------------


def test_the_simulated_evidence_is_the_one_of_the_gate():
    gains = np.random.default_rng(0).uniform(-0.9, 0.1, (20, 50))
    for row, value in zip(gains, prospective.evidence(gains, 0.9), strict=True):
        assert value == pytest.approx(evidence_of_gain(row, 0.9))


def test_the_visits_have_the_planned_risk_and_spread():
    answers, wrong = prospective.sums(200, 1000, 0.05, 0.04, 0.7, np.random.default_rng(0), runs=200)
    rate = wrong / answers
    assert answers.mean() == pytest.approx(700, rel=0.01) and rate.mean() == pytest.approx(0.05, rel=0.02)
    assert rate.std() == pytest.approx(np.sqrt(0.04**2 + 0.05 * 0.95 / 700), rel=0.05)


def test_a_model_at_the_limit_rarely_passes_whatever_the_number_of_visits():
    at_limit = (RULES["risk"], 0.08, 0.9)
    for visits in (40, 200):
        assert prospective.power(visits, at_limit, RULES, 40)["risk"] <= 0.025


def test_the_stored_sample_sizes_follow_from_the_plan():
    stored = json.loads(prospective.OUTPUT.read_text(encoding="utf-8"))
    for name, case in prospective.CASES.items():
        entry = stored["cases"][name]
        visits = entry["visits for a power of 80%"]
        assert prospective.power(visits, case, RULES, 2 / RULES["alpha"]) == entry["power"][str(visits)]
        assert min(entry["power"][str(visits)].values()) >= 0.8
    assert stored["fewest visits without an error"] == 36


def test_the_protocol_quotes_the_computed_sizes():
    text = (ROOT / "docs/research/prospective.md").read_text(encoding="utf-8")
    for entry in json.loads(prospective.OUTPUT.read_text(encoding="utf-8"))["cases"].values():
        cells = [f"{entry[k]:.0%}" for k in ("risk", "standard deviation between visits", "coverage")]
        cells += [str(entry[k]) for k in ("calibration visits for a power of 80%", "visits for a power of 80%")]
        assert f"| {' | '.join(cells)} |" in text
    assert ", ".join(map(str, prospective.VISITS)) in text
    assert prospective.power(300, (0.08, 0.06, 0.7), RULES, 40)["risk"] == pytest.approx(0.23, abs=0.005)


# The manifest -------------------------------------------------------------------------------------


def leaf(rng, day="2027-03-01"):
    """A photograph with a random pattern and a date."""
    image, exif = Image.new("RGB", (160, 120), "green"), Image.Exif()
    draw = ImageDraw.Draw(image)
    for x, y, r, *color in rng.integers(0, 256, (25, 6)):
        draw.ellipse([x - r // 4, y - r // 4, x + r // 4, y + r // 4], fill=tuple(int(c) for c in color))
    exif[0x0132] = f"{day.replace('-', ':')} 10:00:00"
    content = io.BytesIO()
    image.save(content, "JPEG", quality=95, exif=exif)
    return content.getvalue()


@pytest.fixture(scope="module")
def season(tmp_path_factory):
    """Two farms visits in the selection and calibration partitions, and 36 for the test, with three plants each."""
    folder, rng, rows = tmp_path_factory.mktemp("season"), np.random.default_rng(0), []
    for visit, partition in enumerate([*["selection"] * 2, *["calibration"] * 2, *["test"] * 36]):
        day = f"2027-03-{visit % 28 + 1:02d}"
        for label in CLASSES:
            content = leaf(rng, day)
            name = hashlib.sha256(content).hexdigest()
            (folder / f"{name}.jpg").write_bytes(content)
            rows.append([name, "north", f"v{visit}", f"v{visit}-{label}", label, partition, day, "phone A"])
    return folder, pd.DataFrame(rows, columns=prospective.COLUMNS)


def check(tmp_path, table, folder, *more, capsys):
    path = tmp_path / "manifest.csv"
    table.to_csv(path, index=False)
    code = prospective.main(["check", str(path), str(folder), *more])
    return code, capsys.readouterr().out


def test_a_correct_manifest_passes_and_can_be_used_by_the_registry(season, tmp_path, capsys):
    folder, table = season
    assert check(tmp_path, table, folder, capsys=capsys) == (0, "No problem was found.\n")
    found = expected(tmp_path / "manifest.csv")
    assert found.wide and len(np.unique(found.units)) == 40 and set(found.partitions) == set(PARTITIONS)


@pytest.mark.parametrize(
    "change, reason",
    [
        (lambda t: t.drop(columns="device"), "needs the columns"),
        (lambda t: t.assign(device=["", *t.device[1:]]), "Row 2 has no value for device"),
        (lambda t: pd.concat([t, t.iloc[:1]]), "listed 2 times"),
        (lambda t: t.assign(unit=["v9", *t.unit[1:]]), "unit v9 lies in several values of partition"),
        (lambda t: t.assign(group=["v5-healthy", *t.group[1:]]), "group v5-healthy lies in several values of unit"),
        (lambda t: t.assign(label=["rust", *t.label[1:]]), "unknown class rust"),
        (lambda t: t[(t.partition != "calibration") | (t.label != "healthy")], "calibration partition of north lacks"),
        (lambda t: t[t.unit != "v39"], "has 35 visits and needs 36"),
        (lambda t: t.assign(sha256=["0" * 64, *t.sha256[1:]]), "1 photographs are missing or differ"),
        (lambda t: t.assign(day=t.day.where(t.unit != "v3", "2027-04-09")), "and not on 2027-04-09"),
    ],
)
def test_a_problem_of_the_manifest_is_named(season, tmp_path, capsys, change, reason):
    folder, table = season
    code, text = check(tmp_path, change(table), folder, capsys=capsys)
    assert code == 1 and reason in text


def test_copies_of_other_plants_and_of_examined_photographs_are_found(season, tmp_path, capsys):
    """A smaller, turned copy of one photograph takes the place of another, and a second one was examined before."""
    folder, table = season
    place, known = tmp_path / "photographs", tmp_path / "known"
    place.mkdir(), known.mkdir()
    for name in table.sha256:
        (place / f"{name}.jpg").write_bytes((folder / f"{name}.jpg").read_bytes())

    def copy(name, target):
        with Image.open(folder / f"{name}.jpg") as image:
            content, exif = io.BytesIO(), image.getexif()
            image.rotate(90, expand=True).resize((90, 120)).save(content, "JPEG", quality=90, exif=exif)
        found = hashlib.sha256(content.getvalue()).hexdigest()
        (target / f"{found}.jpg").write_bytes(content.getvalue())
        return found

    copy(table.sha256[3], known)
    table = table.assign(sha256=[*table.sha256[:10], copy(table.sha256[94], place), *table.sha256[11:]])
    table.loc[10, "day"] = table.day[94]
    table.loc[table.unit == table.unit[10], "day"] = table.day[94]
    for name in table.sha256[table.unit == table.unit[10]]:
        if name != table.sha256[10]:
            table = table[table.sha256 != name]
    code, text = check(tmp_path, table, place, "--examined", str(known), capsys=capsys)
    assert code == 1 and "shows the same as the examined" in text and "of different plants show the same" in text


# The distance between the partitions --------------------------------------------------------------


def test_similar_photographs_in_different_partitions_are_counted(season):
    folder, table = season
    described = audit.describe_all([folder / f"{n}.jpg" for n in table.sha256[:12]])
    described.append(
        {**described[0], "thumbnail": described[0]["thumbnail"][:, ::-1], "hash": described[0]["turned"][0]}
    )
    parts, labels = [*["test"] * 12, "calibration"], [*table.label[:12], "healthy"]
    found = neighbours.crossing(neighbours.likenesses(described), parts, labels)
    assert found["0.95"] == {"pairs": 1, "with different classes": 1, "by partitions": {"calibration / test": 1}}
    assert neighbours.crossing(neighbours.likenesses(described), ["test"] * 13, labels)["0.8"]["pairs"] == 0


def test_groups_are_joined_if_nobody_rested_longer():
    start = pd.to_datetime(["2023-02-02 10:00:00", "2023-02-02 10:01:00", "2023-02-02 10:00:20", "2023-02-03 10:00:20"])
    end = start + pd.to_timedelta([5, 3, 30, 1], "s")
    numbers = neighbours.chains(start, end, 10)
    assert list(numbers) == [0, 1, 1, 2] or len(set(numbers)) == 3
    assert len(set(neighbours.chains(start, end, 15))) == 2 and len(set(neighbours.chains(start, end, 5))) == 4


def test_the_times_of_the_groups_and_their_neighbours():
    rows = [
        ("test", "a", "10:00:00"),
        ("test", "a", "10:00:04"),
        ("calibration", "b", "10:00:25"),
        ("test", "c", "12:00:00"),
    ]
    table = pd.DataFrame(
        [("x", p, "healthy", g) for p, g, _ in rows], columns=["collection", "partition", "label", "group"]
    )
    found = neighbours.times(table, [f"2023:02:02 {t}" for *_, t in rows])
    assert list(found.group) == ["a", "b", "c"] and str(found.end[0]).endswith("10:00:04")
    close = neighbours.nearest(found)
    assert (close["10"], close["30"], close["600"]) == (0.0, 0.5, 0.5)
    assert len(neighbours.times(table, ["", *["2023:02:02 10:00:00"] * 3])) == 3
