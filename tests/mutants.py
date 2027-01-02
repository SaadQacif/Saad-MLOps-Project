"""Insert one small fault after the other into the statistical modules and count the ones that the tests detect.

    uv run --with mutmut==3.10.0 python tests/mutants.py FOLDER

FOLDER must not exist. The program copies the repository there, so the working copy is never changed, runs mutmut, and
writes results/mutation.json with the counts of every module and every fault that no test detected. It takes about
twenty minutes on four processors. docs/research/verification.md describes the result.
"""

import json
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULES = ("bets", "signature", "shift/gate", "shift/review", "shift/selective")  # they decide about a release
TESTS = ("bets", "boundaries", "guarantees", "gate", "prospective", "operating", "days", "shift", "monitor", "field")
# Changes of a text, such as the one of an error message, are not inserted, because the tests do not repeat all texts.
SETTINGS = f"""
[tool.mutmut]
source_paths = ["src"]
only_mutate = {json.dumps([f"src/potato_leaf/{m}.py" for m in MODULES])}
also_copy = ["docs", "web", "README.md", "research", "params.yaml", "artifacts", "results", "data", "paper"]
pytest_add_cli_args = ["-p", "no:warnings", "-x", "-q"]
pytest_add_cli_args_test_selection = {json.dumps([f"tests/test_{t}.py" for t in TESTS])}
disable_mutation_types = ["string"]
"""
LEFT_OUT = (
    ".git",
    ".dvc",
    ".venv",
    "node_modules",
    "mlruns",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    "photographs",
)
DETECTED = (1, 3)  # the exit codes of pytest after a failed test and after an error


def change(folder, name):
    """The lines that a fault removes and adds."""
    shown = subprocess.run(["mutmut", "show", name], cwd=folder, capture_output=True, text=True, check=True).stdout
    return [line.strip() for line in shown.splitlines() if re.match(r"[+-][^+-]", line)]


def kind(lines):
    """`message` for the text of an error, `default` for an argument that repeats or widens a default, or `other`."""
    old, new = (" ".join(x for x in lines if x[0] == sign) for sign in "-+")
    if re.search(r"raise \w+\(None\)", new):
        return "message"
    return "default" if re.search(r"dtype=|encoding=|newline=|astype\(|strict=|kind=", old) else "other"


def main(folder):
    shutil.copytree(ROOT, folder, ignore=shutil.ignore_patterns(*LEFT_OUT))
    with open(folder / "pyproject.toml", "a", encoding="utf-8") as f:
        f.write(SETTINGS)
    subprocess.run(["mutmut", "run", "--max-children", "4"], cwd=folder, check=True)
    summarise(folder)


def summarise(folder):
    found, counts = [], {}
    for module in MODULES:
        codes = json.loads((folder / f"mutants/src/potato_leaf/{module}.py.meta").read_text())["exit_code_by_key"]
        states = Counter("detected" if c in DETECTED else "not detected" if c == 0 else "other" for c in codes.values())
        counts[f"{module}.py"] = {"inserted": len(codes), **states}
        for name in (n for n, code in codes.items() if code not in DETECTED):
            lines = change(folder, name)
            function = re.sub(r"^x_|^xǁ", "", name.split(".")[-1].split("__mutmut")[0]).replace("ǁ", ".")
            found.append({"module": f"{module}.py", "function": function, "kind": kind(lines), "change": lines})
    totals = {k: sum(c.get(k, 0) for c in counts.values()) for k in ("inserted", "detected")}
    result = {"tool": "mutmut 3.10.0", **totals, "modules": counts, "not detected": found}
    (ROOT / "results/mutation.json").write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", "utf-8")
    print(json.dumps(counts, indent=1), Counter(f["kind"] for f in found))


def table(result):
    """The table of docs/research/verification.md, which tests/test_docs.py compares with the page."""
    rows = [[f"`{m}`", c["inserted"], c["detected"], c.get("not detected", 0)] for m, c in result["modules"].items()]
    rows.append(["all", *(f"{sum(row[i] for row in rows):,}" for i in (1, 2, 3))])
    lines = (["Module", "Inserted faults", "Detected", "Not detected"], ["---"] * 4, *rows)
    return "\n".join("| " + " | ".join(map(str, line)) + " |" for line in lines)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
