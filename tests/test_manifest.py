"""Download by range requests, and the rules that assign the field photographs to partitions."""

import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from potato_leaf import CLASSES
from potato_leaf.shift import collect, manifest


@pytest.fixture
def server():
    """A ZIP file behind a function that serves byte ranges and records what was asked."""
    rng, content = np.random.default_rng(0), io.BytesIO()
    files = {f"EARLYBLT_1/Earlyblt{i}.JPG": rng.bytes(int(rng.integers(20_000, 60_000))) for i in range(30)}
    with zipfile.ZipFile(content, "w", zipfile.ZIP_DEFLATED) as f:
        for name, data in files.items():
            f.writestr(name, data)
        f.writestr("__MACOSX/EARLYBLT_1/._Earlyblt0.JPG", b"x")
    data, asked = content.getvalue(), []

    def read(address, start, end):
        asked.append((start, end))
        return data[start:end]

    return files, data, asked, read


def test_one_photograph_costs_one_request(server):
    files, data, asked, read = server
    with collect.RemoteArchive("somewhere", len(data), read) as content:
        assert {e.filename for e in collect.photographs(content)} == set(files)
        opened, chosen = len(asked), list(files)[::7]
        for name in chosen:
            assert content.fetch(name) == files[name]
    assert len(asked) == opened + len(chosen)
    assert sum(end - start for start, end in asked[opened:]) < sum(len(files[n]) + 2000 for n in chosen)


def test_a_damaged_photograph_is_noticed(server):
    files, data, _, read = server
    name = list(files)[5]
    with collect.RemoteArchive("somewhere", len(data), read) as content:
        middle = content.getinfo(name).header_offset + 5000
        broken = data[:middle] + bytes([data[middle] ^ 1]) + data[middle + 1 :]
        content.remote.fetch = lambda _, start, end: broken[start:end]
        with pytest.raises((zipfile.BadZipFile, zipfile.zlib.error)):
            content.fetch(name)


def test_only_the_listed_content_is_stored(tmp_path, monkeypatch):
    import hashlib

    monkeypatch.setattr(collect, "FOLDER", tmp_path)
    row = pd.Series({"sha256": hashlib.sha256(b"leaf").hexdigest(), "file": "../../a.jpg", "archive": "a.zip"})
    collect.store(row, b"leaf")
    assert [p.name for p in tmp_path.iterdir()] == [f"{row.sha256}.jpg"]
    with pytest.raises(SystemExit):
        collect.store(row, b"another leaf")


def test_bursts_follow_the_gaps_and_not_the_order_of_the_rows():
    taken = ["2023:02:15 10:00:30", "2023:02:15 10:00:00", "2023:02:15 10:00:08", "2023:02:15 10:00:16", ""]
    number = manifest.bursts(taken, 10)
    assert number[1] == number[2] == number[3] != number[0]


def photographs(seed=0):
    """A collection in which bursts of 1 to 8 photographs were taken on every day that the rules name."""
    rng, rows = np.random.default_rng(seed), []
    healthy = [f"2023-01-{d}" for d in range(17, 28)]
    days = {c: [*manifest.ADAPTATION_DAYS[c], *(healthy if c == "healthy" else manifest.BLIGHT_DAYS)] for c in CLASSES}
    for label, chosen in days.items():
        for day in chosen:
            for _ in range(int(rng.integers(20, 160))):
                group = len(rows)
                rows += [(label, day, group, f"{group}-{k}.jpg") for k in range(int(rng.integers(1, 9)))]
    table = pd.DataFrame(rows, columns=["label", "day", "group", "file"])
    return table.assign(archive="a.zip", sha256=[f"{i:064x}" for i in range(len(table))])


@pytest.mark.parametrize("seed", range(4))
def test_the_partitions_share_no_group_and_no_day_of_a_blight(seed):
    table = photographs(seed)
    found = manifest.assign(table, photographs(seed + 10))
    first = found[found.collection == "tanzania-2023"]
    assert first.sha256.is_unique
    assert (found.groupby(["collection", "group"]).partition.nunique() == 1).all()
    adapted = first.partition == "adaptation"
    for label in CLASSES:
        mine = first.label == label
        assert not set(first.day[mine & adapted]) & set(first.day[mine & ~adapted])
    for _, part in first[~adapted].groupby("partition"):
        assert part.label.value_counts().nunique() == 1, "every class has the same number of photographs"
        assert part.groupby("group").size().max() <= manifest.PER_GROUP
    chosen = first[~adapted].groupby(["label", "day"]).group.nunique()
    assert chosen["early_blight"].to_dict() == chosen["late_blight"].to_dict(), "the day does not separate the blights"


def test_a_group_with_two_classes_is_left_out():
    table = photographs()
    table.loc[0, "group"] = table.group.max()
    assert table.group.max() not in set(manifest.consistent(table).group)


def test_the_assignment_does_not_depend_on_chance():
    table = photographs(1)
    pd.testing.assert_frame_equal(manifest.assign(table, table), manifest.assign(table, table))
