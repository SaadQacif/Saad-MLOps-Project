"""Connects every principal claim with its evidence: python -m potato_leaf.claims.

`research/claims.yaml` lists the claims. Each of them is an observation, the result of a simulation or an analytical
statement. The first two kinds name the places in the result files from which their numbers are read, so a claim
contains no number of its own. An analytical statement names its proof and the test of its implementation.

This command writes `research/provenance.json`, which gives for every claim the sentence with its numbers, the exact
values, the file with its checksum, the step of the pipeline that wrote the file with its command and its inputs, and
the recorded executions. The names of the fields follow the terms entity, activity and agent of the W3C recommendation
PROV. The command also writes `paper/numbers.tex` and `paper/tables`, from which the article takes every result. They
are not part of the repository, which contains the article as `paper/main.pdf`.
"""

import json
import re
from pathlib import Path

import yaml

from .config import ROOT
from .predict import checksum
from .shift import tables

CLAIMS, RECORD, NUMBERS = (ROOT / p for p in ("research/claims.yaml", "research/provenance.json", "paper/numbers.tex"))
PIPELINES = ("dvc.yaml", "research/dvc.yaml")
TABLES = ROOT / "paper/tables"  # tables of the report that the article contains as well
ARTICLE = ("images", "alignments", "hypotheses", "sums", "risk_by_class", "parts", "references", "equal_shares")
ARTICLE += ("promotion",)
COLUMNS = {"sums": 6}  # the article shows the first columns only
WORDS = {
    "_": " ",
    "external ": "",
    "Tanzania ": "",
    "DINOv2 ViT-S/14": "DINOv2",
    "p, adjusted": "adjusted p",
    "Chosen on PlantVillage": "DINOv2",
    "Baseline": "Served classifier",
}
WORKFLOWS = ".github/workflows"
OTHERS = {  # result files that no pipeline writes, because they describe a machine or the tests
    "results/benchmark.json": ("python tests/benchmark.py IMAGE", f"{WORKFLOWS}/measure.yml"),
    "results/kubernetes.json": ("python tests/check_kubernetes.py MODEL", f"{WORKFLOWS}/measure.yml"),
    "results/mutation.json": ("python tests/mutants.py FOLDER",),
    "research/reproduction.json": ("python tests/compare_study.py FILE", f"{WORKFLOWS}/research.yml"),
}
KINDS = ("observation", "simulation", "analytical")
ROLES = ("confirmatory", "descriptive", "exploratory", "design")


def percent(value, digits=1):
    return f"{100 * value + 1e-9:.{digits}f}"


def shown(value, style):
    """The text of a value. `style` is a name below, or a format such as `.2f`."""
    if style == "percent":
        return f"{percent(value)}%"
    if style == "interval":
        return f"{percent(value['value'])}% ({percent(value['low'])} to {percent(value['high'])})"
    if style == "points":
        low, high = (f"{100 * value[k]:+.1f}" for k in ("low", "high"))
        return f"{100 * value['difference']:+.1f} ({low} to {high})"
    if style == "p":
        return "below 0.001" if value < 0.001 else f"{value:.3f}"
    if style == "count":
        return f"{value:,}"
    return format(value, style)


def pick(content, place):
    """The value at a place, which is a list of keys and positions.

    `{key: value}` selects one entry of a list, and `{largest: key}` the largest value that its entries have.
    """
    for key in place:
        if isinstance(key, dict) and "largest" in key:
            content = max(entry[key["largest"]] for entry in content)
        elif isinstance(key, dict):
            ((name, wanted),) = key.items()
            content = next(entry for entry in content if entry[name] == wanted)
        else:
            content = content[key]
    return content


def steps():
    """Every step of both pipelines, with the command, the inputs and the outputs, by its name."""
    found = {}
    for file in PIPELINES:
        for name, stage in yaml.safe_load((ROOT / file).read_text(encoding="utf-8"))["stages"].items():
            each = {name: stage}
            if "foreach" in stage:
                template = json.dumps(stage["do"])
                each = {f"{name}@{i}": json.loads(template.replace("${item}", i)) for i in stage["foreach"]}
            for title, entry in each.items():
                lists = entry.get("deps", ()), [*entry.get("outs", ()), *entry.get("metrics", ())]
                inputs, outputs = ([next(iter(v)) if isinstance(v, dict) else v for v in part] for part in lists)
                found[f"{file}:{title}"] = {"command": entry["cmd"], "inputs": inputs, "outputs": outputs}
    return found


def writers(file, known):
    """The steps that write a file, a folder that contains it, or files in this folder."""

    def inside(a, b):
        return a == b or a.startswith(f"{b}/")

    return [n for n, step in known.items() if any(inside(file, o) or inside(o, file) for o in step["outputs"])]


def history(names, known):
    """These steps and all steps before them, which wrote their inputs."""
    used, queue = {}, list(names)
    while queue:
        name = queue.pop()
        if name not in used:
            used[name] = known.get(name) or dict(zip(("command", "workflow"), OTHERS[name], strict=False))
            queue += [n for file in used[name].get("inputs", ()) for n in writers(file, known)]
    return dict(sorted(used.items()))


def execution(listed):
    """One execution with its commit, its machines and the checksums of its comparison and of its logs."""
    files = [listed[k] for k in ("record", "logs", "workflow") if k in listed]
    found = json.loads((ROOT / listed["record"]).read_text(encoding="utf-8")) if "record" in listed else {}
    known = {k: found[k] for k in ("run", "commit", "date", "processors", "excessive") if k in found}
    return listed | known | {"sha256": {f: checksum(ROOT / f) for f in files}}


def record():
    """The content of the record."""
    listed, known, contents, claims = yaml.safe_load(CLAIMS.read_text(encoding="utf-8")), steps(), {}, []
    for claim in listed["claims"]:
        entry = {k: claim[k] for k in ("id", "kind", "role") if k in claim}
        if claim["kind"] == "analytical":
            entry |= {k: claim[k] for k in ("statement", "proof", "tests")}
        else:
            values = []
            for place in claim["values"]:
                file = place["file"]
                if file not in contents:
                    contents[file] = json.loads((ROOT / file).read_text(encoding="utf-8"))
                value = pick(contents[file], place["at"])
                values.append(
                    {
                        "text": shown(value, place["as"]),
                        "value": value,
                        "entity": file,
                        "at": place["at"],
                        "activity": next(iter(writers(file, known)), file),
                    }
                )
            entry |= {"statement": claim["statement"].format(*(v["text"] for v in values)), "values": values}
        claims.append(entry | {"documents": claim.get("documents", [])})
    used = history({v["activity"] for c in claims for v in c.get("values", ())}, known)
    data = {f for step in used.values() for f in step.get("inputs", ()) if not f.endswith((".py", ".lock"))}
    data |= {v["entity"] for c in claims for v in c.get("values", ())}
    generated = ("artifacts/", "data/raw/", "data/processed/", "research/photographs/", "research/features/")
    tracked = [f for f in sorted(data) if (ROOT / f).is_file() and not f.startswith(generated)]
    return {
        "description": "Evidence for the principal claims, written by `python -m potato_leaf.claims`.",
        "agent": listed["agent"],
        "claims": claims,
        "entities": {f: {"sha256": checksum(ROOT / f)} for f in tracked},
        "activities": used,
        "executions": [execution(e) for e in listed["executions"]],
    }


def latex(found):
    r"""Macros for every number. \\claim{name} gives the first one of a claim, \\claim[2]{name} the second.

    \\plain does the same without the sign for per cent, for the columns of a table.
    """
    lines = ["% Written by `python -m potato_leaf.claims` from research/claims.yaml. Do not edit."]
    lines.append(r"\newcommand{\claim}[2][1]{\csname claim@#2@#1\endcsname}")
    lines.append(r"\newcommand{\plain}[2][1]{\csname plain@#2@#1\endcsname}")
    for claim in found["claims"]:
        for i, value in enumerate(claim.get("values", ()), 1):
            text = re.sub(r"(?<![\w.-])-(?=\d)", "$-$", value["text"]).replace("+", "$+$")
            for name, form in (("claim", text.replace("%", r"\%")), ("plain", text.replace("%", ""))):
                lines.append(rf"\expandafter\def\csname {name}@{claim['id']}@{i}\endcsname{{{form}}}")
    return "\n".join(lines) + "\n"


def tabular(text, columns=None):
    """The first columns of a table of the report in LaTeX. A repeated value in the first column is shown once."""
    for old, new in WORDS.items():
        text = text.replace(old, new)
    text = re.sub(r"(?<![\w.-])-(?=\d)", "$-$", text).replace("+", "$+$").replace("%", r"\%")
    text = re.sub(r"([\d.]+)e-0?(\d+)", r"$\1 \\cdot 10^{-\2}$", text)
    lines = [[cell.strip() for cell in line.strip("| ").split(" | ")][:columns] for line in text.splitlines()]
    head, rows = [rf"\makecell[lb]{{{v.replace(', ', r', \\ ')}}}" if ", " in v else v for v in lines[0]], lines[2:]
    lines = [rf"\begin{{tabular}}{{@{{}}{'l' * len(head)}@{{}}}}", r"\toprule", " & ".join(head) + r" \\", r"\midrule"]
    for i, row in enumerate(rows):
        again = i > 0 and row[0] == rows[i - 1][0]
        if i and not again and len({r[0] for r in rows}) < len(rows):
            lines.append(r"\addlinespace")
        lines.append(" & ".join(["" if again else row[0], *row[1:]]) + r" \\")
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}"]) + "\n"


def arrivals(measured):
    """Latency and refusals if photographs arrive at random times, from the measurements of the service."""
    head = ["Share of the capacity", "Sent per second", "Answered per second", "Median (ms)", "95% (ms)", "99% (ms)"]
    rows = [
        [f"{r['share_of_capacity']:.0%}", f"{r['sent_per_second']:.0f}", f"{r['answers_per_second']:.0f}"]
        + [f"{r[k]:,.0f}" for k in ("p50_ms", "p95_ms", "p99_ms")]
        + [f"{r['refused_busy'] / (r['answered'] + r['refused_busy']):.0%}"]
        for r in measured["arrivals"]
    ]
    return tables.table([*head, "Refused"], rows)


def main():
    found = record()
    RECORD.write_text(json.dumps(found, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    Path(NUMBERS).parent.mkdir(exist_ok=True)
    NUMBERS.write_text(latex(found), encoding="utf-8")
    TABLES.mkdir(exist_ok=True)
    results = tables.load()
    for name in ARTICLE:
        (TABLES / f"{name}.tex").write_text(
            tabular(getattr(tables, name)(results), COLUMNS.get(name)), encoding="utf-8"
        )
    measured = json.loads((ROOT / "results/benchmark.json").read_text(encoding="utf-8"))
    (TABLES / "arrivals.tex").write_text(tabular(arrivals(measured)), encoding="utf-8")
    for claim in found["claims"]:
        print(f"{claim['id']}: {claim['statement']}")


if __name__ == "__main__":
    main()
