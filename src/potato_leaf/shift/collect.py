"""Download the field photographs that the study uses and compare them with its manifest.

    python -m potato_leaf.shift.collect [COLLECTION]

research/data/targets.csv lists every photograph with its collection, class, checksum, group and partition. The
collections are published on Zenodo as ZIP files. Whole files are downloaded where the study uses many of their
photographs, and single photographs are read from the others by range requests. Only the listed photographs are kept.
"""

import hashlib
import http.client
import io
import json
import sys
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import pandas as pd

from ..config import ROOT, load_params

TARGETS = ROOT / "research/data/targets.csv"
FOLDER = ROOT / "research/photographs"
BLOCK = 64 * 2**20
READERS = 6  # archives that are read at the same time
# seconds between the attempts to read the same bytes, 35 minutes in total, because an outage of the server can last
WAITS = (5, 10, 20, 40, 80, 160, *6 * [300])


def targets(path=None):
    return pd.read_csv(path or TARGETS, dtype={"sha256": str, "group": str})


def request(address, start=None, end=None):
    """Read an address, or its bytes from `start` up to `end`. The server can state with an error how long to wait."""
    headers = {"User-Agent": "potato-leaf (research pipeline)"}
    if start is not None:
        headers["Range"] = f"bytes={start}-{end - 1}"
    for wait in (*WAITS, None):
        try:
            with urllib.request.urlopen(urllib.request.Request(address, headers=headers), timeout=300) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or wait is None:
                raise
            time.sleep(max(wait, min(300, int(error.headers.get("Retry-After") or 0) + 1)))
        except (OSError, http.client.HTTPException):  # also a connection that ends in the middle of the answer
            if wait is None:
                raise
            time.sleep(wait)


@lru_cache
def api(record):
    """The files of a Zenodo record, with their size, checksum and address."""
    files = json.loads(request(f"https://zenodo.org/api/records/{record}"))["files"]
    return tuple(sorted(files, key=lambda f: f["key"]))


def download(file, folder, workers=4):
    """Fetch one file of a record in blocks and compare it with the checksum that Zenodo publishes."""
    folder.mkdir(parents=True, exist_ok=True)
    path, digest = folder / file["key"], hashlib.md5(usedforsecurity=False)
    starts = range(0, file["size"], BLOCK)
    with open(path, "wb") as target, ThreadPoolExecutor(workers) as pool:
        for block in pool.map(lambda s: request(file["links"]["self"], s, min(s + BLOCK, file["size"])), starts):
            digest.update(block)
            target.write(block)
    if f"md5:{digest.hexdigest()}" != file["checksum"]:
        raise SystemExit(f"{file['key']} does not have the checksum that Zenodo publishes.")
    return path


class Remote(io.RawIOBase):
    """A file on a server that supports range requests. It reads `ahead` bytes at once, if that is more than asked."""

    def __init__(self, address, size, read=request):
        self.address, self.size, self.fetch = address, size, read
        self.position, self.start, self.data, self.ahead = 0, 0, b"", 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        self.position = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence] + offset
        return self.position

    def read(self, count=-1):
        left = max(0, self.size - self.position)
        count = left if count < 0 else min(count, left)
        if not (self.start <= self.position and self.position + count <= self.start + len(self.data)):
            end = min(self.size, self.position + max(count, self.ahead))
            self.start, self.data = self.position, self.fetch(self.address, self.position, end)
        found = self.data[self.position - self.start : self.position - self.start + count]
        self.position += len(found)
        return found


class RemoteArchive(zipfile.ZipFile):
    """A ZIP file on a server. One photograph costs one request, and its CRC-32 is compared."""

    def __init__(self, address, size, read=request):
        self.remote = Remote(address, size, read)
        super().__init__(self.remote)

    def fetch(self, name):
        entry = self.getinfo(name)
        self.remote.ahead = entry.compress_size + len(entry.filename) + 1024
        return self.read(entry)


def archive(file):
    return RemoteArchive(file["links"]["self"], file["size"])


def photographs(content):
    """The entries of a ZIP file that are photographs, without the copies that macOS adds."""
    kinds = (".jpg", ".jpeg", ".png")
    return [
        e
        for e in content.infolist()
        if not e.is_dir() and "__MACOSX" not in e.filename and e.filename.lower().endswith(kinds)
    ]


def extract_all(path, folder):
    """Write all photographs of a local ZIP file under their base names, which are the names in the manifest."""
    folder.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as content:
        for entry in photographs(content):
            (folder / Path(entry.filename).name).write_bytes(content.read(entry))
    return folder


def place(row):
    """Where a listed photograph is stored. The checksum names the file, so no name in an archive becomes a path."""
    return FOLDER / f"{row.sha256}.jpg"


def store(row, content):
    if hashlib.sha256(content).hexdigest() != row.sha256:
        raise SystemExit(f"{row.file} in {row.archive} differs from research/data/targets.csv.")
    place(row).write_bytes(content)


def collect(record, rows, by):
    """All photographs of one collection that are not stored yet."""
    FOLDER.mkdir(parents=True, exist_ok=True)
    missing = rows[[not place(r).exists() for r in rows.itertuples()]]
    files = {file["key"]: file for file in api(record)} if len(missing) else {}

    def singly(part):
        key, wanted = part
        with archive(files[key]) as content:
            for row in wanted.itertuples():
                store(row, content.fetch(row.file))

    def whole(part):
        key, wanted = part
        path = download(files[key], FOLDER)
        with zipfile.ZipFile(path) as content:
            entries = {Path(e.filename).name: e for e in photographs(content)}
            for row in wanted.itertuples():
                store(row, content.read(entries[row.file]))
        path.unlink()

    if by == "photograph":
        with ThreadPoolExecutor(READERS) as pool:
            list(pool.map(singly, missing.groupby("archive")))
    else:
        for part in missing.groupby("archive"):
            whole(part)


def main(only=None):
    settings, rows = load_params(ROOT / "research/params.yaml")["collections"], targets()
    if only and only not in settings:
        raise SystemExit(f"{only} is none of the collections {', '.join(settings)}.")
    for name, chosen in rows[rows.collection == only if only else slice(None)].groupby("collection"):
        collect(settings[name]["record"], chosen, settings[name]["by"])
        print(f"{name}: {len(chosen)} photographs have the checksums of the manifest", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
