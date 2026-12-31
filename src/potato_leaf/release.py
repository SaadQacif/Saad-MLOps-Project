"""Decides which model is served and keeps the record of every decision.

    python -m potato_leaf.release propose               compare the new model with the served one
    python -m potato_leaf.release rollback --reason ..  go back to the model served before
    python -m potato_leaf.release status                show the served model and the history

Exit codes: 0 the command took effect, 1 the new model was rejected, 2 nothing could be decided and
nothing changed. docs/promotion.md states the rules.
"""

import argparse
import contextlib
import json
import os
import shutil
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from . import CLASSES
from .bets import e_value
from .config import BUNDLE, EVIDENCE, REGISTRY, ROOT, fingerprint, load_params
from .predict import FILES, BundleError, checksum, read_bundle

CONDITIONS = ("color", "swapped_test", "rotated", "darker", "blurred")


class Refused(Exception):
    """Nothing can be decided. The served model stays as it is."""


# Evidence ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Evidence:
    """Share of right answers of each leaf, measured while the leaf was held out of training."""

    recipe: str  # identifies how the model was trained
    protocol: str  # identifies the photographs, the splits and the image changes
    leaves: np.ndarray
    labels: np.ndarray
    scores: np.ndarray  # one row per leaf, one column per condition

    def __post_init__(self):
        shape = (len(self.leaves), len(CONDITIONS))
        if self.scores.shape != shape or self.labels.shape != shape[:1]:
            raise Refused(f"The evidence has shape {self.scores.shape}, expected {shape}.")
        if not np.all((self.scores >= 0) & (self.scores <= 1)):
            raise Refused("The evidence holds a score that is missing or outside 0 to 1.")
        if set(self.labels.tolist()) != set(range(len(CLASSES))) or len(set(self.leaves)) != len(self.leaves):
            raise Refused("The evidence does not cover every class once per leaf.")

    def save(self, path):
        np.savez_compressed(path, **{k: getattr(self, k) for k in self.__dataclass_fields__})

    @classmethod
    def load(cls, path):
        try:
            with np.load(path, allow_pickle=False) as arrays:
                values = {k: arrays[k] for k in cls.__dataclass_fields__}
        except Exception as error:
            raise Refused(f"The evidence cannot be read: {error}") from error
        return cls(**values | {k: str(values[k]) for k in ("recipe", "protocol")})


# Decision ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Decision:
    release: bool
    checks: list = field(default_factory=list)

    @property
    def failed(self):
        return [c["check"] for c in self.checks if not c["passed"]]


def views(evidence):
    """The quantities that the rules speak about, one value per leaf."""
    everything = evidence.scores.mean(axis=1)
    yield from ((f"accuracy, {c}", evidence.scores[:, i]) for i, c in enumerate(CONDITIONS))
    yield from ((f"recall, {name}", everything[evidence.labels == i]) for i, name in enumerate(CLASSES))


def decide(new, served, rules):
    """Compare a new model with the served one. `served` is None before the first release.

    Every check must pass. Each one wrongly passes with probability at most alpha, so a model that
    breaks any single rule is released with probability at most alpha.
    """
    needed = 1 / rules["alpha"]
    checks = []

    def add(name, difference, margin):
        value = e_value(difference, margin)
        mean = round(float(np.mean(difference)), 4)
        checks.append({"check": name, "mean": mean, "evidence": float(f"{value:.4g}"), "passed": value >= needed})

    quantities = dict(views(new))
    for name, scores in quantities.items():
        floor = rules["floor"][name]
        add(f"{name}: at least {floor:.0%}", scores - 1, 1 - floor)
    if served is not None:
        if new.protocol != served.protocol or not np.array_equal(new.leaves, served.leaves):
            raise Refused("The two models were not measured on the same leaves in the same way.")
        before = dict(views(served))
        for name, scores in quantities.items():
            loss = rules["loss"][name]
            add(f"{name}: loses less than {loss:.0%}", scores - before[name], loss)
        add("mean accuracy: improves", new.scores.mean(axis=1) - served.scores.mean(axis=1), 0.0)
    return Decision(all(c["passed"] for c in checks), checks)


# Registry ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class State:
    served: str | None = None
    earlier: tuple = ()  # models that a rollback can return to, oldest first
    withdrawn: frozenset = frozenset()


def replay(events):
    """The state after a list of events. An event that the rules do not allow stops the replay."""
    state = State()
    for event in events:
        action, model = event["action"], event["model"]
        if action == "release":
            if model == state.served or model in state.withdrawn:
                raise Refused(f"The history releases {model}, which was served or withdrawn at the time.")
            earlier = tuple(m for m in state.earlier if m != model)
            earlier += (state.served,) if state.served else ()
            state = State(model, earlier, state.withdrawn)
        elif action == "rollback":
            if not state.earlier or model != state.earlier[-1]:
                raise Refused("The history holds a rollback with no model to return to.")
            state = State(model, state.earlier[:-1], state.withdrawn | {state.served})
        elif action != "reject":
            raise Refused(f"The history holds an unknown action, {action!r}.")
    return state


def write(path, text):
    """Replace a file in one step, so that a reader sees the old text or the new one."""
    part = path.with_name(path.name + ".part")
    with open(part, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(part, path)


class Registry:
    """A folder with one unchangeable copy of each released model and the history of decisions.

    The history alone defines which model is served. Each line holds its own checksum and the one of the
    line before it, so an edited or missing line is noticed. `pointer` repeats the served model for Docker
    Compose.
    """

    def __init__(self, folder=REGISTRY, pointer=None):
        self.folder = Path(folder)
        self.history = self.folder / "history.jsonl"
        self.pointer = Path(pointer or ROOT / ".env")

    @contextlib.contextmanager
    def lock(self):
        """One controller at a time. A lock left by a killed process has to be removed by hand."""
        path = self.folder / "lock"
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            os.close(os.open(path, os.O_CREAT | os.O_EXCL))
        except FileExistsError as error:
            raise Refused(f"Another release is running. If none is, delete {path}.") from error
        except OSError as error:
            raise Refused(f"The registry cannot be reached: {error}") from error
        try:
            yield
        finally:
            path.unlink(missing_ok=True)

    def events(self):
        try:
            lines = self.history.read_text(encoding="utf-8").splitlines() if self.history.exists() else []
            events = [json.loads(line) for line in lines]
        except (OSError, ValueError) as error:
            raise Refused(f"The history cannot be read: {error}") from error
        before = ""
        for number, event in enumerate(events, 1):
            content = {k: v for k, v in event.items() if k != "sum"}
            if event.get("before") != before or event.get("sum") != fingerprint(content):
                raise Refused(f"Line {number} of the history was changed, or a line before it is missing.")
            before = event["sum"]
        return events

    def state(self):
        return replay(self.events())

    def record(self, event):
        events = self.events()
        event = {"time": datetime.now(UTC).isoformat(timespec="seconds"), **event}
        event["before"] = events[-1]["sum"] if events else ""
        events.append(event | {"sum": fingerprint(event)})
        replay(events)
        write(self.history, "".join(json.dumps(e) + "\n" for e in events))

    def point(self):
        """Repeat the served model in the pointer file. Safe to run again after an interruption."""
        served = self.state().served
        if served:
            write(self.pointer, f"MODEL={served}\n")

    def bundle(self, model):
        return self.folder / "models" / model

    def verify(self, model):
        """Refuse a stored model whose files are missing or changed."""
        try:
            read_bundle(self.bundle(model))
        except BundleError as error:
            raise Refused(f"The stored copy of model {model} is damaged. {error}") from error

    def store(self, bundle, model):
        target = self.bundle(model)
        if target.exists():
            return self.verify(model)
        part = target.with_name(f"{model}.part")
        shutil.rmtree(part, ignore_errors=True)
        part.mkdir(parents=True)
        for name in (*FILES, "bundle.json"):
            shutil.copyfile(Path(bundle) / name, part / name)
        os.replace(part, target)

    def store_evidence(self, evidence):
        """Keep the measurements that decided a release under the name of their checksum."""
        folder = self.folder / "evidence"
        folder.mkdir(parents=True, exist_ok=True)
        part = folder / "part.npz"
        evidence.save(part)
        name = checksum(part)
        os.replace(part, folder / f"{name}.npz")
        return name

    def evidence(self, model):
        """The measurements with which a model was last released."""
        name = [e["evidence"] for e in self.events() if (e["action"], e["model"]) == ("release", model)][-1]
        path = self.folder / "evidence" / f"{name}.npz"
        if not path.exists() or checksum(path) != name:
            raise Refused(f"The stored evidence of model {model} is missing or was changed.")
        return Evidence.load(path)

    def propose(self, bundle, evidence, rules):
        """Release or reject a new model. Any error leaves the served model as it was."""
        with self.lock(), unchanged_on_error():
            info = read_bundle(bundle)
            model = info["version"]
            if evidence.recipe != info["recipe"]:
                raise Refused("The evidence was measured for another training recipe.")
            state = self.state()
            if model == state.served:
                raise Refused(f"Model {model} is already served.")
            if model in state.withdrawn:
                raise Refused(f"Model {model} was withdrawn by a rollback.")
            if state.served:
                self.verify(state.served)
            decision = decide(evidence, self.evidence(state.served) if state.served else None, rules)
            event = {"action": "reject", "model": model, "replaces": state.served, "failed": decision.failed}
            if decision.release:
                self.store(bundle, model)
                event |= {"action": "release", "evidence": self.store_evidence(evidence)}
            self.record(event)
            self.point()
            return decision

    def rollback(self, reason):
        """Serve the model that was served before and withdraw the present one for good."""
        with self.lock(), unchanged_on_error():
            state = self.state()
            if not state.earlier:
                raise Refused("There is no earlier model to return to.")
            self.verify(state.earlier[-1])
            self.record({"action": "rollback", "model": state.earlier[-1], "replaces": state.served, "reason": reason})
            self.point()
            return state.earlier[-1]


@contextlib.contextmanager
def unchanged_on_error():
    try:
        yield
    except BundleError as error:
        raise Refused(str(error)) from error
    except OSError as error:
        raise Refused(f"The registry cannot be written: {error}") from error


def main(argv=None):
    parser = argparse.ArgumentParser(description="Release, reject or withdraw a model.")
    commands = parser.add_subparsers(dest="command", required=True)
    propose = commands.add_parser("propose")
    propose.add_argument("--bundle", type=Path, default=BUNDLE)
    propose.add_argument("--evidence", type=Path, default=EVIDENCE / "released.npz")
    commands.add_parser("rollback").add_argument("--reason", required=True)
    commands.add_parser("status")
    args = parser.parse_args(argv)
    registry = Registry()
    try:
        if args.command == "propose":
            decision = registry.propose(args.bundle, Evidence.load(args.evidence), load_params()["release"])
            for c in decision.checks:
                print(f"{'pass' if c['passed'] else 'FAIL'}  {c['check']}  (evidence {c['evidence']:.3g})")
            print("released" if decision.release else "rejected", "| serving", registry.state().served)
            return 0 if decision.release else 1
        if args.command == "rollback":
            print("serving", registry.rollback(args.reason))
            return 0
        registry.point()
        for event in registry.events():
            print(event["time"], event["action"], event["model"], event.get("reason") or "; ".join(event["failed"]))
        print("serving", registry.state().served)
        return 0
    except Refused as error:
        print(f"nothing changed: {error}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
