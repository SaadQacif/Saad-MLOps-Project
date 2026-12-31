"""Decides which model is served and keeps the record of every decision.

    python -m potato_leaf.release propose               compare the new model with the served one
    python -m potato_leaf.release rollback --reason ..  go back to the model served before
    python -m potato_leaf.release status                show the served model and the history
                                                        (--accept-history after a lost checkpoint)

Exit codes: 0 the command took effect, 1 the new model was rejected, 2 nothing could be decided and
nothing changed. docs/promotion.md states the rules.
"""

import argparse
import contextlib
import csv
import json
import os
import shutil
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from . import CLASSES
from .bets import e_value
from .config import BUNDLE, EVIDENCE, MANIFEST, REGISTRY, ROOT, fingerprint, load_params, source
from .predict import BundleError, checksum, read_bundle

CONDITIONS = ("color", "swapped_test", "rotated", "darker", "blurred")


ACCEPT = "Compare it with another record, such as MLflow, and then run `status --accept-history`."


class Refused(Exception):
    """Nothing can be decided. The served model stays as it is."""


# Evidence ---------------------------------------------------------------------------------------


def protocol(params, manifest=MANIFEST):
    """Identifies the photographs, the splits and the image changes with which a recipe is measured."""
    setting = params["evaluate"]
    parts = [checksum(manifest), setting["folds"], setting["repeats"], CONDITIONS]
    return fingerprint([*parts, source("images"), source("versions")])


def true_labels(manifest=MANIFEST):
    """The class of every leaf, as the manifest of the photographs has it."""
    with open(manifest, encoding="utf-8", newline="") as f:
        labels = {row["leaf_id"]: CLASSES.index(row["label"]) for row in csv.DictReader(f)}
    return dict(sorted(labels.items()))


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


def evidence_needed(rules, proposal):
    """What each check of the proposal with this number has to reach.

    The k-th proposal on the same leaves may err with probability alpha / (k (k + 1)). These shares add up
    to alpha, so repeated proposals do not wear the promise down.
    """
    return proposal * (proposal + 1) / rules["alpha"]


def decide(new, served, rules, proposal=1):
    """Compare a new model with the served one. `served` is None before the first release.

    Every check must pass. docs/statistics.md says under which conditions a model that breaks a rule is
    released with probability at most alpha, and what holds when the leaves are cross-validated.
    """
    needed = evidence_needed(rules, proposal)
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
        if not np.array_equal(new.labels, served.labels):
            raise Refused("The two measurements give a leaf different classes.")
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
    line before it, so an edited line or a gap is noticed. A chain that ends too early still looks whole, so
    `checkpoint`, a file outside the folder, remembers how far the history had come. `pointer` repeats the
    served model for Docker Compose.
    """

    def __init__(self, folder=REGISTRY, pointer=None, manifest=MANIFEST):
        self.folder = Path(folder)
        self.history = self.folder / "history.jsonl"
        self.pointer = Path(pointer or ROOT / ".env")
        self.checkpoint = self.pointer.with_name(".release-checkpoint")
        self.manifest = manifest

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

    def chain(self):
        """The lines of the history, if every line fits its checksum and the line before it."""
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

    def events(self):
        """The history, if it also reaches as far as the checkpoint."""
        events = self.chain()
        try:
            known = json.loads(self.checkpoint.read_text(encoding="utf-8")) if self.checkpoint.exists() else None
            if known is None and not events:
                return events
            if known is None:
                raise Refused(f"The checkpoint {self.checkpoint} is missing. {ACCEPT}")
            reached = events[known["lines"] - 1]["sum"] if known["lines"] else ""
        except (IndexError, KeyError, TypeError, ValueError, OSError):
            reached = known = None
        if known is None or reached != known["sum"]:
            raise Refused(f"The history does not contain the last known decision. Lines are missing. {ACCEPT}")
        return events

    def mark(self, events):
        """Remember outside the folder how far the history has come."""
        write(self.checkpoint, json.dumps({"lines": len(events), "sum": events[-1]["sum"] if events else ""}) + "\n")

    def state(self):
        return replay(self.events())

    def record(self, event):
        events = self.events()
        self.mark(events)
        event = {"time": datetime.now(UTC).isoformat(timespec="seconds"), **event}
        event["before"] = events[-1]["sum"] if events else ""
        events.append(event | {"sum": fingerprint(event)})
        replay(events)
        write(self.history, "".join(json.dumps(e) + "\n" for e in events))

    def point(self):
        """Repeat the end of the history in the two files outside. Safe to run again after an interruption."""
        events = self.events()
        if events:
            self.mark(events)
        if served := replay(events).served:
            write(self.pointer, f"MODEL={served}\n")

    def bundle(self, model):
        return self.folder / "models" / model

    def release_of(self, model):
        """The latest event that released this model, or None."""
        return next((e for e in reversed(self.events()) if (e["action"], e["model"]) == ("release", model)), None)

    def verify(self, model):
        """Return the description of a stored model. Refuse a copy that is damaged, or is another model."""
        try:
            info = read_bundle(self.bundle(model))
            description = checksum(self.bundle(model) / "bundle.json")
        except BundleError as error:
            raise Refused(f"The stored copy of model {model} is damaged. {error}") from error
        if info["version"] != model:
            raise Refused(f"The stored copy of model {model} is model {info['version']}.")
        event = self.release_of(model)
        if event and event["bundle"] != description:
            raise Refused(f"The description of model {model} is not the one that was released.")
        return info

    def store(self, bundle, model):
        """Copy a bundle into the registry and return the checksum of its description."""
        target = self.bundle(model)
        if self.release_of(model) is None:  # what an interrupted release may have left
            shutil.rmtree(target, ignore_errors=True)
        if not target.exists():
            self.copy(bundle, target)
        self.verify(model)
        return checksum(target / "bundle.json")

    def copy(self, bundle, target):
        part = target.with_name(f"{target.name}.part")
        shutil.rmtree(part, ignore_errors=True)
        part.mkdir(parents=True)
        for name in (*read_bundle(bundle)["sha256"], "bundle.json"):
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
        name = self.release_of(model)["evidence"]
        path = self.folder / "evidence" / f"{name}.npz"
        if not path.exists() or checksum(path) != name:
            raise Refused(f"The stored evidence of model {model} is missing or was changed.")
        return Evidence.load(path)

    def check_evidence(self, evidence, info):
        """Refuse evidence that belongs to other photographs, other settings or another recipe."""
        if evidence.recipe != info["recipe"]:
            raise Refused("The evidence was measured for another training recipe.")
        if info["manifest_sha256"] != checksum(self.manifest):
            raise Refused("The model was trained on photographs that differ from the manifest.")
        if evidence.protocol != protocol(load_params(), self.manifest):
            raise Refused("The evidence was measured with another protocol.")
        labels = true_labels(self.manifest)
        if evidence.leaves.tolist() != list(labels) or evidence.labels.tolist() != list(labels.values()):
            raise Refused("The leaves or classes of the evidence differ from the manifest.")

    def propose(self, bundle, evidence, rules):
        """Release or reject a new model. Any error leaves the served model as it was."""
        with self.lock(), unchanged_on_error():
            info = read_bundle(bundle)
            model = info["version"]
            self.check_evidence(evidence, info)
            state = self.state()
            if model == state.served:
                raise Refused(f"Model {model} is already served.")
            if model in state.withdrawn:
                raise Refused(f"Model {model} was withdrawn by a rollback.")
            if state.served:
                self.verify(state.served)
            proposal = 1 + sum(e.get("protocol") == evidence.protocol for e in self.events())
            decision = decide(evidence, self.evidence(state.served) if state.served else None, rules, proposal)
            event = {"action": "reject", "model": model, "replaces": state.served, "failed": decision.failed}
            event |= {"protocol": evidence.protocol, "proposal": proposal}
            if decision.release:
                event |= {"action": "release", "bundle": self.store(bundle, model)}
                event |= {"evidence": self.store_evidence(evidence)}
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
    commands.add_parser("status").add_argument(
        "--accept-history", action="store_true", help="trust the history as it is and write a new checkpoint"
    )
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
        if args.accept_history:
            registry.mark(registry.chain())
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
