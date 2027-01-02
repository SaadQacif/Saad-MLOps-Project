"""Connects every principal claim with its evidence: python -m potato_leaf.claims.

`research/claims.yaml` lists the claims. Each of them is an observation, the result of a simulation or an analytical
statement. The first two kinds name the places in the result files from which their numbers are read, so a claim
contains no number of its own. An analytical statement names its proof and the test of its implementation.

This command writes `research/provenance.json`, which gives for every claim the sentence with its numbers, the exact
values, the file with its checksum, the step of the pipeline that wrote the file with its command and its inputs, and
the recorded executions. It also writes `paper/numbers.tex`, from which the article takes every number. The names of the
fields follow the terms entity, activity and agent of the W3C recommendation PROV.
"""

import json
import re
from pathlib import Path

import yaml

from .config import ROOT
from .predict import checksum

CLAIMS, RECORD, NUMBERS = (ROOT / p for p in ("research/claims.yaml", "research/provenance.json", "paper/numbers.tex"))
PIPELINES = ("dvc.yaml", "research/dvc.yaml")
WORKFLOWS = ".github/workflows"
OTHERS = {  # result files that no pipeline writes, because they describe a machine
    "results/benchmark.json": ("python tests/benchmark.py IMAGE", f"{WORKFLOWS}/measure.yml"),
    "results/kubernetes.json": ("python tests/check_kubernetes.py MODEL", f"{WORKFLOWS}/test.yml"),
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
    """The value at a place, which is a list of keys and positions. `{key: value}` selects one entry of a list."""
    for key in place:
        if isinstance(key, dict):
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
            used[name] = known.get(name) or dict(zip(("command", "workflow"), OTHERS[name], strict=True))
            queue += [n for file in used[name].get("inputs", ()) for n in writers(file, known)]
    return dict(sorted(used.items()))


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
        "executions": listed["executions"],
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
            text = value["text"] if value["text"][0] in "+-" else value["text"].replace(" to ", "--")
            text = re.sub(r"(?<![\w.-])-(?=\d)", "$-$", text).replace("+", "$+$")
            for name, form in (("claim", text.replace("%", r"\%")), ("plain", text.replace("%", ""))):
                lines.append(rf"\expandafter\def\csname {name}@{claim['id']}@{i}\endcsname{{{form}}}")
    return "\n".join(lines) + "\n"


def main():
    found = record()
    RECORD.write_text(json.dumps(found, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    Path(NUMBERS).parent.mkdir(exist_ok=True)
    NUMBERS.write_text(latex(found), encoding="utf-8")
    for claim in found["claims"]:
        print(f"{claim['id']}: {claim['statement']}")


if __name__ == "__main__":
    main()
