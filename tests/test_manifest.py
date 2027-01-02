"""Download by range requests, and the rules that assign the field photographs to partitions."""

import http.client
import io
import urllib.error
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


def test_near_duplicates_leave_one_photograph_and_no_conflict():
    taken = ["2023:02:15 10:00:00", "2023:02:15 10:00:05", "2023:02:15 10:00:12", "2023:02:15 11:00:00", *[""] * 5]
    labels = ["early_blight"] * 3 + ["late_blight"] + ["healthy"] * 5
    table = pd.DataFrame({"taken": taken, "label": labels, "file": list("abcdefghi")})
    found = manifest.organize(table, [(0, 1), (2, 3), (4, 8)], gap=10, block=2)
    assert found.file.tolist() == ["a", "e", "f", "g", "h"], "b and i are copies, c and d carry two classes"
    assert found.group.nunique() == 3, "one burst and two blocks of two"
    assert found.day.tolist() == ["2023-02-15", "", "", "", ""]


def test_the_assignment_does_not_depend_on_chance():
    table = photographs(1)
    pd.testing.assert_frame_equal(manifest.assign(table, table), manifest.assign(table, table))


def test_the_manifest_is_built_from_the_archives(tmp_path, monkeypatch):
    """Copies, a photograph in two classes, a broken file, and a second collection that is read by range requests."""
    import json

    from PIL import Image

    rng = np.random.default_rng(0)

    def photo(taken):
        image = Image.fromarray(rng.integers(0, 256, (8, 8, 3), dtype=np.uint8)).resize((320, 240), Image.BICUBIC)
        notes, data = Image.Exif(), io.BytesIO()
        notes[306] = taken
        image.save(data, "JPEG", exif=notes if taken else b"", quality=90)
        return data.getvalue()

    days = {
        "earlyblt": ["2023:02:15", "2023:01:27", "2023:02:02", "2023:02:23"],
        "lateblt": ["2023:02:14", "2023:01:27", "2023:02:02", "2023:02:23"],
        "healthy": ["2023:01:08", "2023:01:17", "2023:01:21", "2023:01:25"],
    }
    files = {}
    for kind, chosen in days.items():
        for day in chosen:
            for k in range(8):
                files[f"{kind}/{kind}{len(files)}.jpg"] = photo(f"{day} 10:{k:02d}:00")
    names = list(files)
    files["earlyblt/earlyblt900.jpg"] = files[names[0]]  # a copy
    files["lateblt/lateblt901.jpg"] = files[names[1]]  # the same photograph in another class
    files["healthy/healthy902.jpg"] = files[names[-1]][:500]  # cut short
    archives = {}
    for kind in days:
        with zipfile.ZipFile(tmp_path / f"{kind}.zip", "w") as f:
            [f.writestr(n, d) for n, d in files.items() if n.startswith(kind)]
        archives[f"{kind}.zip"] = (tmp_path / f"{kind}.zip").read_bytes()
    for kind in ("EARLYBLT", "LATEBLT", "HEALTHY"):
        with zipfile.ZipFile(tmp_path / f"{kind}_1.zip", "w") as f:
            for k in range(20):
                taken = "" if kind == "HEALTHY" else f"2024:12:13 09:{k:02d}:00"
                f.writestr(f"{kind}_1/{kind.lower()}{k}.JPG", photo(taken))
        archives[f"{kind}_1.zip"] = (tmp_path / f"{kind}_1.zip").read_bytes()

    def download(file, folder):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / file["key"]).write_bytes(archives[file["key"]])
        return folder / file["key"]

    def remote(file):
        data = archives[file["key"]]
        return collect.RemoteArchive("x", len(data), lambda _, start, end: data[start:end])

    records = {1: [k for k in archives if "_" not in k], 2: [k for k in archives if "_" in k]}
    settings = {
        "tanzania-2023": {"record": 1, "gap": 10},
        "tanzania-2025": {"record": 2, "every": 2, "start": 1, "gap": 30, "block": 2},
    }
    monkeypatch.setattr(manifest, "api", lambda record: [{"key": k} for k in records[record]])
    monkeypatch.setattr(manifest, "download", download)
    monkeypatch.setattr(manifest, "archive", remote)
    monkeypatch.setattr(manifest, "load_params", lambda _: {"collections": settings})
    monkeypatch.setattr(manifest, "WORK", tmp_path / "work")
    monkeypatch.setattr(manifest, "TARGETS", tmp_path / "data/targets.csv")
    monkeypatch.setattr(manifest, "COUNTS", tmp_path / "results/collections.json")
    with pytest.raises(SystemExit):
        manifest.main(["--verfy"])  # a misspelled option writes nothing
    assert not manifest.TARGETS.exists()
    manifest.main([])
    table, about = collect.targets(manifest.TARGETS), json.loads(manifest.COUNTS.read_text())
    assert set(table.partition) == {"adaptation", "selection", "calibration", "test", "replication"}
    assert about["tanzania-2023"]["unreadable"] == 1
    assert about["tanzania-2023"]["contents_with_several_classes"] == 1
    assert about["tanzania-2023"]["identical_to_another_file"]["early_blight"] == 1
    assert about["tanzania-2025"]["photographs"] == {"early_blight": 10, "healthy": 10, "late_blight": 10}
    assert about["tanzania-2025"]["groups"]["healthy"] == 5, "blocks of two neighbouring numbers"
    assert names[1].split("/")[1] not in set(table.file), "its class is unknown"
    manifest.main(["--verify"])
    manifest.TARGETS.write_text("another manifest")
    with pytest.raises(SystemExit):
        manifest.main(["--verify"])


def test_a_broken_connection_is_tried_again(monkeypatch):
    """The server may end the connection in the middle of an answer, which is not an OSError."""
    answers = [http.client.IncompleteRead(b"half"), ConnectionResetError(), b"whole"]

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *details):
            return False

        def read(self):
            answer = answers.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return answer

    monkeypatch.setattr(collect.urllib.request, "urlopen", lambda *a, **k: Response())
    monkeypatch.setattr(collect.time, "sleep", lambda seconds: None)
    assert collect.request("https://example.org/file") == b"whole" and not answers
    answers.extend([http.client.IncompleteRead(b"")] * (len(collect.WAITS) + 1))
    with pytest.raises(http.client.IncompleteRead):
        collect.request("https://example.org/file")


def test_an_outage_of_the_server_is_waited_out(monkeypatch):
    """Errors of the server are followed by longer and longer pauses, and by the one that the server asks for."""
    answers, pauses = [], []

    def urlopen(request, timeout):
        code, headers = answers.pop(0)
        raise urllib.error.HTTPError(request.full_url, code, "error", headers, None)

    monkeypatch.setattr(collect.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(collect.time, "sleep", pauses.append)
    answers.extend([(500, {})] * 2 + [(429, {"Retry-After": "60"}), (404, {})])
    with pytest.raises(urllib.error.HTTPError, match="404"):
        collect.request("https://example.org/file")
    assert pauses == [5, 10, 61] and not answers
    answers.extend([(503, {})] * (len(collect.WAITS) + 1))
    with pytest.raises(urllib.error.HTTPError, match="503"):
        collect.request("https://example.org/file")
    assert sum(pauses[3:]) > 30 * 60 and not answers
