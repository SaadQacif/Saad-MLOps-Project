"""The record that connects the principal claims with their evidence, and the numbers of the article."""

import json
import re
import shutil
import subprocess
import tarfile
import unicodedata

import pytest
import yaml

from potato_leaf import claims
from potato_leaf.config import ROOT
from potato_leaf.predict import checksum

LISTED = yaml.safe_load(claims.CLAIMS.read_text(encoding="utf-8"))
STORED = json.loads(claims.RECORD.read_text(encoding="utf-8"))

# numbers of the record that the article leaves out: claims, and single values by their position
LEFT_OUT = {"laboratory-accuracy", "laboratory-mixed", "laboratory-border", "laboratory-web", "promotion-simulation"}
LEFT_OUT |= {"h1", "h2", "h3", "certificate-by-sums", "similar-photographs", "service-overload", "service-start"}
LEFT_OUT |= {"cluster-faults", ("days", 1), ("distances", 2), ("distances", 3), ("service-latency", 1)}


def plain(text):
    """The text without spaces, signs for per cent and LaTeX commands, which the text of a PDF does not keep."""
    text = unicodedata.normalize("NFKC", text.replace(r"\cdot", "\u00b7"))
    text = text.replace("\u2212", "-").replace("\u22c5", "\u00b7")
    return re.sub(r"\\[a-zA-Z]+(?:\[\w+\])?|[$\\{}_^,%\s]", "", text)


@pytest.fixture(scope="module")
def article():
    """The text of the article, which pdftotext of the package Poppler reads from the PDF."""
    if shutil.which("pdftotext") is None:
        pytest.skip("pdftotext is missing")
    command = ["pdftotext", "-raw", str(ROOT / "paper/main.pdf"), "-"]
    return subprocess.run(command, capture_output=True, text=True, encoding="utf-8", check=True).stdout


@pytest.fixture
def written(tmp_path, monkeypatch):
    """The macros and the tables that the command writes for the article."""
    for name in ("RECORD", "NUMBERS", "TABLES"):
        monkeypatch.setattr(claims, name, tmp_path / name)
    claims.main()
    return "".join(p.read_text(encoding="utf-8") for p in (*sorted((tmp_path / "TABLES").iterdir()), claims.NUMBERS))


def test_the_stored_record_follows_from_the_results():
    """It fails if a result, a claim or a step of the pipeline changes and the record does not."""
    assert claims.record() == STORED


def test_the_article_contains_the_numbers_of_the_record(article):
    known = {(c["id"], i): v["text"] for c in STORED["claims"] for i, v in enumerate(c.get("values", ()))}
    stated = {k: v for k, v in known.items() if k not in LEFT_OUT and k[0] not in LEFT_OUT}
    assert len(stated) > 60
    text = plain(article)
    assert not {k: v for k, v in stated.items() if plain(v) not in text}


def test_the_tables_of_the_article_follow_from_the_results(article, written):
    rows = [line[:-3].replace("&", " ") for line in written.splitlines() if "&" in line and line.endswith(r" \\")]
    assert len(rows) > 80
    text = plain(article)
    assert not [row for row in rows if plain(row) not in text]


def test_every_number_with_decimals_in_the_article_is_a_result(article, written):
    """Exceptions are the numbers of sections, the probability of a random guess and the version of a licence."""
    body = article[: article.index("\nReferences\n")]
    body = re.sub(r"(?m)^\d\.\d (?=[A-Z])", "", body)
    body = re.sub(r"Sections?\s\d\.\d(?:(?:,| and| to)\s\d\.\d)*", "", body)
    found = {n for n in re.findall(r"(?<![\d.])\d+\.\d+(?![\d.])", body) if n not in written}
    assert found <= {"33.3", "2.0", "3.0"}


def test_every_claim_states_its_kind_and_contains_no_number_of_its_own():
    names = [c["id"] for c in LISTED["claims"]]
    assert len(names) == len(set(names)) >= 30
    for claim in LISTED["claims"]:
        assert claim["kind"] in claims.KINDS and claim["role"] in claims.ROLES, claim["id"]
        places = set(re.findall(r"\{(\d)\}", claim["statement"]))
        assert places == {str(i) for i in range(len(claim.get("values", ())))}, claim["id"]
        assert re.search(r"\d\.\d", claim["statement"]) is None, claim["id"]


def test_every_number_stands_in_the_documents_that_state_the_claim():
    for claim in STORED["claims"]:
        for document in claim["documents"]:
            text = re.sub(r"[%,]", "", (ROOT / document).read_text(encoding="utf-8"))
            for value in claim.get("values", ()):
                assert value["text"].replace("%", "").replace(",", "") in text, (claim["id"], document, value["text"])


def test_every_proof_and_every_test_exists():
    for claim in (c for c in STORED["claims"] if c["kind"] == "analytical"):
        file, name = claim["proof"].split(", ")
        text = (ROOT / file).read_text(encoding="utf-8")
        assert f"**{name}**" in text and "*Proof" in text[text.index(f"**{name}**") :], claim["id"]
        for test in claim["tests"]:
            file, function = test.split("::")
            assert f"def {function}(" in (ROOT / file).read_text(encoding="utf-8"), test


def test_the_history_of_a_result_begins_with_the_photographs():
    used = STORED["activities"]
    for first in ("dvc.yaml:fetch", "research/dvc.yaml:photographs", "research/dvc.yaml:features@dinov2"):
        assert first in used
    for name, entry in STORED["entities"].items():
        assert checksum(ROOT / name) == entry["sha256"], name
    for execution in STORED["executions"]:
        assert execution["sha256"] == {file: checksum(ROOT / file) for file in execution["sha256"]}
        if "record" in execution:
            assert execution["excessive"] == 0 and len(execution["commit"]) == 40
            assert execution["logs"] == f"research/executions/{execution['run']}.tar.xz"
            with tarfile.open(ROOT / execution["logs"]) as logs:
                text = logs.extractfile("./photographs.log").read().decode()
            assert execution["commit"] in text and "photographs have the checksums of the manifest" in text


@pytest.mark.parametrize(
    "value, style, text",
    [
        (0.12345, "percent", "12.3%"),
        ({"value": 0.5, "low": 0.25, "high": 0.75}, "interval", "50.0% (25.0 to 75.0)"),
        ({"difference": -0.01, "low": -0.02, "high": 0.005}, "points", "-1.0 (-2.0 to +0.5)"),
        (0.0004, "p", "below 0.001"),
        (0.0304, "p", "0.030"),
        (12345, "count", "12,345"),
        (1.234, ".2f", "1.23"),
    ],
)
def test_the_text_of_a_value(value, style, text):
    assert claims.shown(value, style) == text


def test_the_place_of_a_value():
    rows = {"a": [{"n": 1, "x": 5}, {"n": 2, "x": 9}, {"n": 3, "x": 7}]}
    assert [
        claims.pick(rows, ["a", p, *more]) for p, more in ((0, ["x"]), ({"n": 3}, ["x"]), ({"largest": "x"}, []))
    ] == [5, 7, 9]


def test_the_macros_of_the_article():
    value = {"text": "-1.0 (-2.0 to +0.5)"}, {"text": "50.0% (25.0 to 75.0)"}
    lines = claims.latex({"claims": [{"id": "x", "values": list(value)}]}).splitlines()
    assert r"\expandafter\def\csname claim@x@1\endcsname{$-$1.0 ($-$2.0 to $+$0.5)}" in lines
    assert r"\expandafter\def\csname claim@x@2\endcsname{50.0\% (25.0 to 75.0)}" in lines
    assert r"\expandafter\def\csname plain@x@2\endcsname{50.0 (25.0 to 75.0)}" in lines
