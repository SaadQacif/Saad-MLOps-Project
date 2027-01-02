"""Decides which model is served and keeps the record of every decision.

    python -m potato_leaf.release propose               compare the new model with the served one
                                                        (--scope field --photographs FOLDER for use on farms)
    python -m potato_leaf.release sample --manifest ..  draw the photographs whose labels the experts review
    python -m potato_leaf.release declare --manifest .. --review .. --bundle ..
                                                        fix the candidates for a set of new field photographs
    python -m potato_leaf.release rollback --reason ..  go back to the model served before
    python -m potato_leaf.release status                show the served model and the history
                                                        (--accept-history after a lost checkpoint)

Every decision about the field is signed by an approver, with --approver and --key. Exit codes: 0 the command took
effect, 1 the new model or the labels were rejected, 2 nothing could be decided and nothing changed.
docs/promotion.md states the rules.
"""

import argparse
import contextlib
import csv
import json
import os
import secrets
import shutil
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from . import CLASSES, signature
from .bets import e_value
from .config import BUNDLE, EVIDENCE, MANIFEST, REGISTRY, ROOT, digest, fingerprint, load_params, source
from .predict import BundleError, checksum, read_bundle
from .scope import FIELD, LABORATORY, SCOPES

CONDITIONS = ("color", "swapped_test", "rotated", "darker", "blurred")


TARGETS, LIMITS = ROOT / "research/data/targets.csv", ROOT / "research/params.yaml"  # of the study in research/
APPROVERS = ROOT / "research/approvers"  # who may sign decisions about the field, in the format of OpenSSH
CLOCK = timedelta(minutes=5)  # by which the clocks of two machines may differ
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
    """What each check of the proposal with this number has to reach on the same leaves.

    The k-th proposal is compared with the model that is served at that time, which can be any of the k - 1 earlier
    ones and depends on the same leaves. Every possible comparison may therefore err with probability
    alpha / (k (k + 1) max(1, k - 1)). Over all comparisons of all proposals these shares add up to alpha at most.
    """
    return proposal * (proposal + 1) * max(1, proposal - 1) / rules["alpha"]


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
    """A release names a model and the scope in which it may be used, and both together count as one entry.

    `plan` is the event that declared the candidates for the field photographs, as long as it can be used. It ends
    with the first change of the served model, because its candidates are compared with the one served before.
    The candidates are numbered through all declarations, and the samples for the review of the labels through all
    manifests. The errors of all of them together therefore stay below one limit, however long the registry is used.
    """

    served: str | None = None
    scope: str = LABORATORY
    earlier: tuple = ()  # releases that a rollback can return to, oldest first
    withdrawn: frozenset = frozenset()
    plan: dict | None = None
    evaluated: frozenset = frozenset()  # candidates of the plan
    before: int = 0  # candidates of all earlier declarations
    total: int = 0  # candidates of all declarations
    samples: tuple = ()  # manifests whose labels were to be reviewed, in their order
    closed: frozenset = frozenset()  # manifests with a complete review

    def refusal(self, model, scope):
        """Why this model cannot be released in this scope, or None."""
        if (model, scope) == (self.served, self.scope):
            return f"Model {model} is already served."
        if {(model, scope), (model, LABORATORY)} & self.withdrawn:
            return f"Model {model} was withdrawn by a rollback."
        if self.served and (self.scope, scope) == (FIELD, LABORATORY):
            return "A model for the field is served. Only a release for the field or a rollback can replace it."
        return None

    def position(self, model):
        """The place of a model among all candidates that were ever declared, from 1. It decides the level of error."""
        names = [c["model"] for c in self.plan["candidates"]] if self.plan else []
        if model not in names:
            raise Refused(f"Model {model} was not declared as a candidate before the evaluation on field photographs.")
        if model in self.evaluated:
            raise Refused(f"Model {model} was already evaluated on these field photographs.")
        return self.before + names.index(model) + 1


def external_record(event):
    """What the release of a model for the field has to state about its evaluation on field photographs."""
    record = event.get("external")
    if not isinstance(record, dict) or not {"evidence", "threshold", "manifest", "proposal", "review"} <= set(record):
        raise Refused(f"The history releases {event['model']} for the field without evidence from the field.")
    return record


def replay(events):
    """The state after a list of events. An event that the rules do not allow stops the replay."""
    state = State()
    for event in events:
        action, model, scope = event["action"], event["model"], event.get("scope", LABORATORY)
        if scope not in SCOPES:
            raise Refused(f"The history holds an unknown scope, {scope!r}.")
        if "external" in event:
            record = external_record(event)
            if record["proposal"] != state.position(model):
                raise Refused("The history gives a candidate for the field another place than its declaration.")
            terms = record["manifest"], record["review"], event["replaces"]
            if terms != tuple(state.plan[k] for k in ("manifest", "review", "model")):
                raise Refused("The history evaluates a candidate for the field on other terms than declared.")
            state = replace(state, evaluated=state.evaluated | {model})
        if action == "sample":
            if event["manifest"] in state.samples or len(event["seed"]) < 32:
                raise Refused("The history draws photographs for the review of the labels a second time.")
            state = replace(state, samples=(*state.samples, event["manifest"]))
        elif action in ("declare", "decline"):
            names = [c["model"] for c in event["candidates"]]
            known = event["manifest"] in state.samples and event["manifest"] not in state.closed
            if not known or model != state.served or not names or len(set(names)) < len(names):
                raise Refused("The history holds a declaration of candidates that the rules do not allow.")
            state = replace(state, closed=state.closed | {event["manifest"]})
            if action == "declare":
                total = state.total + len(names)
                state = replace(state, plan=event, evaluated=frozenset(), before=state.total, total=total)
        elif action == "release":
            if reason := state.refusal(model, scope):
                raise Refused(f"The history holds a release that the rules do not allow. {reason}")
            if event["replaces"] != state.served:
                raise Refused(f"The history releases {model} in place of a model that was not served.")
            if scope == FIELD:
                record = external_record(event)
                other = event["replaces"] not in (None, model)
                if other != bool(record.get("compared_with")):
                    raise Refused(f"The history releases {model} for the field without the comparison that it needs.")
            earlier = tuple(e for e in state.earlier if e != (model, scope))
            earlier += ((state.served, state.scope),) if state.served else ()
            state = replace(state, served=model, scope=scope, earlier=earlier, plan=None, evaluated=frozenset())
        elif action == "rollback":
            if not state.earlier or (model, scope) != state.earlier[-1]:
                raise Refused("The history holds a rollback with no model to return to.")
            if (state.scope == FIELD) != (event.get("withdrawn") == FIELD):
                raise Refused("The history withdraws a model for the field without saying so.")
            # a model that leaves the service is withdrawn completely, and one that stays loses the wider scope
            gone = {(state.served, state.scope)} | ({(state.served, LABORATORY)} if model != state.served else set())
            state = replace(state, served=model, scope=scope, earlier=state.earlier[:-1], plan=None)
            state = replace(state, withdrawn=state.withdrawn | gone, evaluated=frozenset())
        elif action != "reject":
            raise Refused(f"The history holds an unknown action, {action!r}.")
    return state


def concerns_field(event):
    """Does the event need the signature of an approver?"""
    return FIELD in (event.get("scope"), event.get("withdrawn"))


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
    served model and its scope for Docker Compose, and `clearance` the line of its release for the service.

    `manifest` lists the photographs from the laboratory. `examined` are manifests of field photographs whose results
    are known to the people who develop the models, such as the one of the study. None of their photographs can support
    a release. `limits` is the file with the external criteria, so a proposal cannot bring easier ones.

    The checksums show whether the history is complete and unchanged. They do not show who wrote it. Every line about
    the field therefore carries the signature of one of the `approvers`. `signer` is the name and the private key of the
    person who gives the present command.
    """

    def __init__(
        self,
        folder=REGISTRY,
        pointer=None,
        manifest=MANIFEST,
        examined=(TARGETS,),
        limits=LIMITS,
        approvers=APPROVERS,
        signer=None,
    ):
        self.folder = Path(folder)
        self.history = self.folder / "history.jsonl"
        self.pointer = Path(pointer or ROOT / ".env")
        self.checkpoint = self.pointer.with_name(".release-checkpoint")
        self.clearance = self.folder / "served.json"
        self.manifest, self.examined, self.limits = manifest, tuple(examined), limits
        self.approvers, self.signer, self.signed = approvers, signer, set()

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
        before, latest = "", datetime.min.replace(tzinfo=UTC)
        for number, event in enumerate(events, 1):
            content = {k: v for k, v in event.items() if k != "sum"}
            if event.get("before") != before or event.get("sum") != digest(content):
                raise Refused(f"Line {number} of the history was changed, or a line before it is missing.")
            # the time decides whether a key was valid, so nobody may date a decision back behind an earlier one
            time = datetime.fromisoformat(event["time"])
            if not latest <= time <= datetime.now(UTC) + CLOCK:
                raise Refused(f"Line {number} of the history is older than the line before it, or lies in the future.")
            latest = time
            if concerns_field(event):
                self.check_signature(event, number)
            before = event["sum"]
        return events

    def check_signature(self, event, number):
        """Refuse a line about the field that no approver signed. The checksum of the line covers the signature."""
        known = event["sum"], checksum(self.approvers) if Path(self.approvers).exists() else None
        if known in self.signed:
            return
        content = {k: v for k, v in event.items() if k not in ("sum", "signature")}
        text, names = json.dumps(content, sort_keys=True), (event.get("signature"), event.get("approver"))
        try:
            signature.verify(text, *names, self.approvers, event["time"])
        except signature.Invalid as error:
            raise Refused(f"Line {number} of the history decides about the field without authority. {error}") from error
        self.signed.add(known)

    def sign(self, event):
        """Add the name of the approver and the signature, which covers the line and the checksum of the one before."""
        self.need_signer()
        event = event | {"approver": self.signer[0]}
        try:
            event["signature"] = signature.sign(json.dumps(event, sort_keys=True), self.signer[1])
        except signature.Invalid as error:
            raise Refused(str(error)) from error
        return event

    def need_signer(self):
        if self.signer is None:
            raise Refused("A decision about the field needs the signature of an approver (--approver and --key).")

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
        now = datetime.now(UTC).isoformat(timespec="seconds")  # not before the latest event, if another clock is ahead
        event = {"time": max(now, events[-1]["time"] if events else now), **event}
        event["before"] = events[-1]["sum"] if events else ""
        event = self.sign(event) if concerns_field(event) else event
        events.append(event | {"sum": digest(event)})
        replay(events)
        if concerns_field(event):
            self.check_signature(events[-1], len(events))  # the key may belong to nobody on the list
        write(self.history, "".join(json.dumps(e) + "\n" for e in events))

    def point(self):
        """Repeat the end of the history in the files outside it. Safe to run again after an interruption."""
        events = self.events()
        if events:
            self.mark(events)
        state = replay(events)
        if state.served:
            event = self.release_of(state.served, state.scope)
            self.check_external(event)
            write(self.clearance, json.dumps(event) + "\n")
            write(self.pointer, f"MODEL={state.served}\nSCOPE={state.scope}\n")

    def bundle(self, model):
        return self.folder / "models" / model

    def release_of(self, model, scope=None):
        """The latest event that released this model, in the given scope or in any, or None."""
        return next(
            (
                e
                for e in reversed(self.events())
                if (e["action"], e["model"]) == ("release", model) and scope in (None, e.get("scope", LABORATORY))
            ),
            None,
        )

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

    def check_external(self, event):
        """Repeat the decision of a release for the field from the stored evidence, and refuse another outcome."""
        if event.get("scope", LABORATORY) != FIELD:
            return
        from .shift import gate

        record, folder = external_record(event), self.folder / "evidence"
        new = gate.External.load(folder, record["evidence"])
        served = gate.External.load(folder, record["compared_with"]) if record.get("compared_with") else None
        if (new.model, new.bundle, new.manifest) != (event["model"], event["bundle"], record["manifest"]):
            raise Refused(f"The external evidence of model {event['model']} belongs to another model or manifest.")
        if served and served.model != event["replaces"]:
            raise Refused(f"Model {event['model']} was compared with {served.model}, not with the served model.")
        if easier := gate.easier(new.rules, load_params(self.limits)["promotion"]):
            raise Refused(f"Model {event['model']} was released under easier limits than today: {', '.join(easier)}.")
        plan = next((e for e in self.events() if (e["action"], e.get("manifest")) == ("declare", new.manifest)), None)
        if plan is None or (new.model, new.bundle) not in [(c["model"], c["bundle"]) for c in plan["candidates"]]:
            raise Refused(f"Model {event['model']} was not declared before its evaluation on field photographs.")
        manifest = self.check_plan(plan)
        decision, threshold = gate.decide(new, served, new.rules, manifest, record["proposal"])
        if not decision.release or threshold != record["threshold"]:
            raise Refused(f"The stored evidence does not support the release of model {event['model']} for the field.")

    def check_plan(self, plan):
        """The stored manifest of a plan, if its labels were reviewed and its test photographs had not been examined."""
        manifest = self.check_unseen(plan)
        if failed := Decision(False, self.check_labels(plan)).failed:
            raise Refused(f"The review of the labels does not support a release for the field: {', '.join(failed)}.")
        return manifest

    def check_labels(self, plan):
        """The criteria for the labels of a plan, computed from the stored answers of the experts."""
        from .shift import review

        samples = [e for e in self.events() if e["action"] == "sample"]
        found = [(i, e["seed"]) for i, e in enumerate(samples, 1) if e["manifest"] == plan["manifest"]]
        if not found:
            raise Refused("The registry has not drawn the photographs for the review of these labels.")
        folder, rules = self.folder / "evidence", load_params(self.limits)["review"]
        answers = review.load(folder / f"{plan['review']}.json", plan["review"])
        return review.check(answers, folder / f"{plan['manifest']}.csv", rules, found[0][1], found[0][0])

    def check_unseen(self, plan):
        """The stored manifest of a plan, if nobody had examined its test photographs before."""
        from .shift import review

        folder, rows, earlier = self.folder / "evidence", {}, [*plan["examined"]]
        for event in self.events():
            if event["action"] == "declare":
                if event["manifest"] == plan["manifest"]:
                    break
                earlier.append(event["manifest"])
        for name in (plan["manifest"], *earlier):
            path = folder / f"{name}.csv"
            if not path.exists() or checksum(path) != name:
                raise Refused("A stored manifest of field photographs is missing or was changed.")
            rows[name] = review.read(path)
        known = {r["sha256"] for name in earlier for r in rows[name]}
        if seen := sum(r["partition"] == "test" and r["sha256"] in known for r in rows[plan["manifest"]]):
            raise Refused(f"{seen} photographs of the test partition were examined before this declaration.")
        return folder / f"{plan['manifest']}.csv"

    def keep(self, manifest):
        """Copy the manifests that a decision refers to, and return their checksums."""
        folder = self.folder / "evidence"
        folder.mkdir(parents=True, exist_ok=True)
        for path in (manifest, *self.examined):
            shutil.copyfile(path, folder / f"{checksum(path)}.csv")
        return {"manifest": checksum(manifest), "examined": [checksum(m) for m in self.examined]}

    def sample(self, manifest):
        """Draw the photographs whose labels the experts review, and return the seed of the draw.

        The seed is a random number that exists only after the manifest is fixed. Nobody can therefore arrange the
        manifest or the files so that easy photographs are drawn. A manifest is sampled once.
        """
        with self.lock(), unchanged_on_error():
            self.need_signer()
            event = {"action": "sample", "model": self.state().served, "scope": FIELD, "failed": []}
            event |= self.keep(manifest) | {"seed": secrets.token_hex(16)}
            self.check_unseen(event)
            self.record(event)
            self.point()
            return event["seed"]

    def declare(self, bundles, manifest, review):
        """Fix the candidates, their order, the limits and the served model before any of them is evaluated.

        The order decides how much evidence each candidate needs. After this step no other candidate can be evaluated
        on these photographs, so what the evaluation reveals cannot influence which models are compared. The first
        complete review of the labels counts. If it does not confirm them, the manifest cannot be used any more.
        """
        with self.lock(), unchanged_on_error():
            self.need_signer()
            state, folder = self.state(), self.folder / "evidence"
            if state.served is None:
                raise Refused("A model has to be released for the laboratory first.")
            candidates = [
                {"model": read_bundle(b)["version"], "bundle": checksum(Path(b) / "bundle.json")} for b in bundles
            ]
            event = {"action": "declare", "model": state.served, "scope": FIELD, "candidates": candidates}
            event |= self.keep(manifest) | {"review": checksum(review), "failed": []}
            event |= {"limits": load_params(self.limits)["promotion"]}
            shutil.copyfile(review, folder / f"{event['review']}.json")
            self.check_unseen(event)
            checks = self.check_labels(event)
            decision = Decision(all(c["passed"] for c in checks), checks)
            if not decision.release:
                event |= {"action": "decline", "failed": decision.failed}
            self.record(event)
            self.point()
            return decision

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

    def propose(self, bundle, evidence, rules, photographs=None):
        """Release or reject a new model. Any error leaves the served model as it was.

        Without `photographs`, the release holds for the laboratory. With `photographs`, the folder of the field
        photographs, the registry also measures the model on them itself, and a release holds for the field. No
        measurement from outside is accepted. The served model can be proposed for the field as well.
        """
        with self.lock(), unchanged_on_error():
            if photographs:
                self.need_signer()
            info, scope = read_bundle(bundle), FIELD if photographs else LABORATORY
            model, state, events = info["version"], self.state(), self.events()
            if reason := state.refusal(model, scope):
                raise Refused(reason)
            if scope == FIELD:
                state.position(model)  # refuses a model that was not declared
                description = {"model": model, "bundle": checksum(Path(bundle) / "bundle.json")}
                if description not in state.plan["candidates"]:
                    raise Refused(f"The description of model {model} is not the one that was declared.")
            if state.served:
                self.verify(state.served)
            if model == state.served:  # its release for the laboratory rests on this evidence
                evidence = self.evidence(model)
            self.check_evidence(evidence, info)
            proposal = 1 + sum(e.get("protocol") == evidence.protocol for e in events)
            event = {"action": "reject", "model": model, "replaces": state.served}
            if model == state.served:
                decision = Decision(True)
            else:
                before = self.evidence(state.served) if state.served else None
                decision = decide(evidence, before, rules, proposal)
                event |= {"protocol": evidence.protocol, "proposal": proposal}
            if scope == FIELD:
                event["scope"] = FIELD
                if decision.release:
                    decision, event["external"] = self.measure(bundle, model, state, photographs)
            event["failed"] = decision.failed
            if decision.release:
                event |= {"action": "release", "bundle": self.store(bundle, model)}
                event |= {"evidence": self.store_evidence(evidence)}
                self.check_external(event)
            self.record(event)
            self.point()
            return decision

    def measure(self, bundle, model, state, photographs):
        """Measure a declared candidate on the field photographs and decide. The evidence is kept in any case."""
        from .shift import gate
        from .shift.measure import Field, measure

        manifest, folder = self.check_plan(state.plan), self.folder / "evidence"
        field = Field(photographs, manifest, self.limits)
        if field.rules != state.plan["limits"]:
            raise Refused("The limits were changed after the candidates were declared.")
        other = state.served if state.served != model else None
        new = measure(bundle, field)
        served = measure(self.bundle(other), field) if other else None
        place = state.position(model)
        decision, threshold = gate.decide(new, served, field.rules, manifest, place)
        record = {"evidence": new.save(folder), "compared_with": served.save(folder) if served else None}
        record |= {"manifest": new.manifest, "review": state.plan["review"], "proposal": place}
        record |= {"threshold": threshold, "checks": decision.checks}
        return decision, record

    def rollback(self, reason):
        """Serve the model that was served before and withdraw the present one for good."""
        with self.lock(), unchanged_on_error():
            state = self.state()
            if not state.earlier:
                raise Refused("There is no earlier model to return to.")
            model, scope = state.earlier[-1]
            self.verify(model)
            self.check_external(self.release_of(model, scope))
            event = {"action": "rollback", "model": model, "replaces": state.served, "reason": reason}
            event |= {"scope": scope} if scope != LABORATORY else {}
            self.record(event | ({"withdrawn": state.scope} if state.scope != LABORATORY else {}))
            self.point()
            return model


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
    signed = argparse.ArgumentParser(add_help=False)
    signed.add_argument("--approver", help="the name in research/approvers, for decisions about the field")
    signed.add_argument("--key", type=Path, help="the private key of OpenSSH that belongs to this name")
    propose = commands.add_parser("propose", parents=[signed])
    propose.add_argument("--bundle", type=Path, default=BUNDLE)
    propose.add_argument("--evidence", type=Path, default=EVIDENCE / "released.npz")
    propose.add_argument("--scope", choices=SCOPES, default=LABORATORY)
    propose.add_argument("--photographs", type=Path, default=ROOT / "research/photographs")
    sample = commands.add_parser("sample", parents=[signed])
    sample.add_argument("--manifest", type=Path, required=True, help="the field photographs, with their partitions")
    declare = commands.add_parser("declare", parents=[signed])
    declare.add_argument("--manifest", type=Path, required=True, help="the field photographs, with their partitions")
    declare.add_argument("--review", type=Path, required=True, help="written by `shift.labels approve`")
    declare.add_argument("--bundle", type=Path, nargs="+", default=[BUNDLE], help="the candidates in their order")
    commands.add_parser("rollback", parents=[signed]).add_argument("--reason", required=True)
    commands.add_parser("status").add_argument(
        "--accept-history", action="store_true", help="trust the history as it is and write a new checkpoint"
    )
    args = parser.parse_args(argv)
    signer = (args.approver, args.key) if getattr(args, "key", None) and args.approver else None
    registry = Registry(signer=signer)
    try:
        if args.command == "propose":
            photographs = args.photographs if args.scope == FIELD else None
            evidence, rules = Evidence.load(args.evidence), load_params()["release"]
            decision = registry.propose(args.bundle, evidence, rules, photographs)
            for c in decision.checks:
                found = f"evidence {c['evidence']:.3g}" if "evidence" in c else f"{c['value']} of {c['limit']}"
                print(f"{'pass' if c['passed'] else 'FAIL'}  {c['check']}  ({found})")
            state = registry.state()
            print("released" if decision.release else "rejected", "| serving", state.served, "| scope", state.scope)
            return 0 if decision.release else 1
        if args.command == "sample":
            print("seed", registry.sample(args.manifest))
            return 0
        if args.command == "declare":
            decision = registry.declare(args.bundle, args.manifest, args.review)
            for c in decision.checks:
                print(f"{'pass' if c['passed'] else 'FAIL'}  {c['check']}  (at least {c['lower']:.1%})")
            names = [c["model"] for c in registry.events()[-1]["candidates"]]
            print("declared" if decision.release else "declined", *names)
            return 0 if decision.release else 1
        if args.command == "rollback":
            print("serving", registry.rollback(args.reason))
            return 0
        if args.accept_history:
            registry.mark(registry.chain())
        registry.point()
        for event in registry.events():
            named = [c["model"] for c in event.get("candidates", ())]
            why = event.get("reason") or "; ".join(event["failed"] + named)
            print(event["time"], event["action"], event["model"], event.get("scope", LABORATORY), why)
        state = registry.state()
        print("scope", state.scope, "| serving", state.served)
        return 0
    except Refused as error:
        print(f"nothing changed: {error}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
