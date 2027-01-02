"""The record that connects the principal claims with their evidence, and the numbers of the article."""

import json
import re
import tarfile

import pytest
import yaml

from potato_leaf import claims
from potato_leaf.config import ROOT
from potato_leaf.predict import checksum

LISTED = yaml.safe_load(claims.CLAIMS.read_text(encoding="utf-8"))
STORED = json.loads(claims.RECORD.read_text(encoding="utf-8"))


def test_the_stored_record_follows_from_the_results():
    """It fails if a result, a claim or a step of the pipeline changes and the record does not."""
    assert claims.record() == STORED
    assert claims.latex(STORED) == claims.NUMBERS.read_text(encoding="utf-8")


def test_the_tables_of_the_article_follow_from_the_results(tmp_path, monkeypatch):
    for name in ("RECORD", "NUMBERS", "TABLES"):
        monkeypatch.setattr(claims, name, tmp_path / name)
    claims.main()
    made = {p.name: p.read_text(encoding="utf-8") for p in (tmp_path / "TABLES").iterdir()}
    stored = {p.name: p.read_text(encoding="utf-8") for p in (ROOT / "paper/tables").iterdir()}
    assert made == stored and len(made) == len(claims.ARTICLE) + 1


def test_the_article_takes_every_result_from_the_record():
    """Its text contains no number with decimals outside of the macros, apart from constants of the design."""
    text = (ROOT / "paper/main.tex").read_text(encoding="utf-8")
    body = text[text.index(r"\begin{document}") : text.index(r"\appendix")]
    used = re.findall(r"\\(?:claim|plain)(?:\[(\d)\])?\{([\w-]+)\}", body)
    known = {c["id"]: len(c.get("values", ())) for c in STORED["claims"]}
    assert len(used) > 60 and all(int(n or 1) <= known[name] for n, name in used)
    words = re.sub(r"%.*", "", re.sub(r"\\%", " percent", body))
    words = re.sub(
        r"\\(includegraphics|resizebox|begin\{tikzpicture\}).*?(\n\n|\\end\{tikzpicture\})", " ", words, flags=re.S
    )
    found = set(re.findall(r"\d+\.\d+", words)) - {"33.3", "2.0", "3.0"}  # chance, and the two licences
    assert not found, found
    for name in re.findall(r"\\(?:resulttable|widetable)\{(\w+)\}", body):
        assert (ROOT / f"paper/tables/{name}.tex").exists()
    for name in re.findall(r"\\drawn(?:\[1\])?\{(\w+)\}", body):
        assert (ROOT / f"paper/figures/{name}.pdf").exists()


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
