"""The DVC stages name everything they depend on and everything they write.

The imports of every module are read from its source, also the ones inside functions. A stage has to list the modules
that its commands reach, the locked package versions, and the files of settings and data that it reads.
"""

import ast
import re
from functools import cache

import pytest
import yaml

from potato_leaf.config import ROOT, load_params

SOURCE = ROOT / "src/potato_leaf"
# The registry imports the evaluation on field photographs only for a release in that scope, which no stage asks for.
NOT_REACHED = {("release", "shift.gate"), ("release", "shift.measure"), ("release", "shift.review"), ("api", "server")}
STAGES = {
    f"{file}:{name}": stage
    for file in ("dvc.yaml", "research/dvc.yaml")
    for name, stage in yaml.safe_load((ROOT / file).read_text(encoding="utf-8"))["stages"].items()
}


def path_of(module):
    place = SOURCE / module.replace(".", "/") if module else SOURCE
    return place / "__init__.py" if place.is_dir() else place.with_suffix(".py")


@cache
def imported(module):
    """The modules of this package that one module imports, runs in a process of its own, or reads as text."""
    package = module.split(".")[:-1] if path_of(module).name != "__init__.py" else module.split(".")
    found, tree = set(), ast.parse(path_of(module).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and re.fullmatch(r"potato_leaf\.[\w.]+", str(node.value)):
            found.add(node.value.removeprefix("potato_leaf."))
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "source" and node.args:
            found |= {a.value for a in node.args if isinstance(a, ast.Constant)}
        if not isinstance(node, ast.ImportFrom) or not node.level:
            continue
        base = package[: len(package) - node.level + 1]
        parts = [*base, *(node.module.split(".") if node.module else [])]
        name = ".".join(parts)
        inside = {".".join([*parts, a.name]) for a in node.names}
        modules = {m for m in inside if path_of(m).exists()}
        found |= modules or ({name} if path_of(name).exists() else set())
    return {m for m in found if (module, m) not in NOT_REACHED}


def reached(modules):
    """All modules that are imported from the given ones, and the packages that hold them."""
    found, open_ = set(), set(modules)
    while open_:
        module = open_.pop()
        found.add(module)
        open_ |= imported(module) - found
    return found | {"", *({"shift"} if any(m.startswith("shift") for m in found) else ())}


def settled(stage):
    """A stage with its template filled in. All members of `foreach` share their modules."""
    return stage["do"] if "foreach" in stage else stage


def listed(entries):
    return {next(iter(e)) if isinstance(e, dict) else e for e in entries or ()}


@pytest.mark.parametrize("name", STAGES)
def test_a_stage_depends_on_every_module_that_it_runs(name):
    stage = settled(STAGES[name])
    commands = [stage["cmd"]] if isinstance(stage["cmd"], str) else stage["cmd"]
    modules = reached({re.match(r"python -m potato_leaf\.(\S+)", c)[1] for c in commands})
    needed = {str(path_of(m).relative_to(ROOT)) for m in modules} | {"uv.lock"}
    code = {d for d in listed(stage["deps"]) if d.endswith(".py") or d == "uv.lock"}
    assert code == needed, f"missing {sorted(needed - code)}, superfluous {sorted(code - needed)}"


def test_every_result_of_the_study_has_a_stage():
    """The files in research/results and research/data are outputs, or the input that the frozen stage verifies."""
    written, members = set(), STAGES["research/dvc.yaml:network"]["foreach"]
    for name, stage in STAGES.items():
        if name.startswith("research"):
            outs = listed(settled(stage).get("outs"))
            written |= {out.replace("${item}", m) for out in outs for m in members}
            written |= listed(stage["deps"]) if stage.get("frozen") else set()
    files = {p.relative_to(ROOT) for folder in ("results", "data") for p in (ROOT / "research" / folder).rglob("*")}
    for file in (f for f in files if (ROOT / f).is_file()):
        assert str(file) in written or any(str(p) in written for p in file.parents), file


def test_every_stage_names_settings_that_exist():
    for name, stage in STAGES.items():
        for entry in settled(stage).get("params", ()):
            file, keys = next(iter(entry.items())) if isinstance(entry, dict) else ("params.yaml", [entry])
            for key in keys:
                found = load_params(ROOT / file)
                for part in key.replace("${item}", "mobilenet").split("."):
                    assert part in found, f"{name}: {file} has no {key}"
                    found = found[part]
