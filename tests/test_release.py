"""The release rules and the registry, including interrupted and damaged states."""

import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, precondition, rule

from potato_leaf import CLASSES, release
from potato_leaf.config import MANIFEST, load_params
from potato_leaf.predict import FILES, checksum, identity
from potato_leaf.release import (
    CONDITIONS,
    Decision,
    Evidence,
    Refused,
    Registry,
    decide,
    evidence_needed,
    main,
    protocol,
    true_labels,
)

RULES = load_params()["release"]
PROTOCOL = protocol(load_params())
LEAVES, LABELS = np.array(list(true_labels())), np.array(list(true_labels().values()))


def evidence(level=0.97, protocol=PROTOCOL, recipe="r", labels=LABELS, **changes):
    """Scores near `level`, with chosen classes or conditions set to another level."""
    rng = np.random.default_rng(0)
    scores = np.full((len(LABELS), len(CONDITIONS)), float(level))
    scores += rng.choice([-0.02, 0.02], scores.shape)
    for name, value in changes.items():
        if name in CLASSES:
            scores[CLASSES.index(name) == LABELS] = value
        else:
            scores[:, CONDITIONS.index(name)] = value
    return Evidence(recipe, protocol, LEAVES, labels, scores.clip(0, 1))


# Rules ------------------------------------------------------------------------------------------


def test_first_release_needs_every_floor():
    assert decide(evidence(), None, RULES).release
    for part in (*CLASSES, *CONDITIONS):
        outcome = decide(evidence(**{part: 0.7}), None, RULES)
        assert not outcome.release
        assert any(part in name for name in outcome.failed)


def test_a_gain_does_not_excuse_a_loss():
    """Better on average, but worse on one class: 5 points more accuracy, 23 points less recall of healthy leaves."""
    rules = RULES | {"floor": dict.fromkeys(RULES["floor"], 0.5)}
    served = evidence(0.90, healthy=0.99)
    new = evidence(0.95, healthy=0.76)
    assert new.scores.mean() > served.scores.mean()
    outcome = decide(new, served, rules)
    assert not outcome.release
    assert outcome.failed == ["recall, healthy: loses less than 15%"]


def test_an_equal_model_does_not_replace_the_served_one():
    outcome = decide(evidence(), evidence(), RULES)
    assert outcome.failed == ["mean accuracy: improves"]
    assert decide(evidence(0.985), evidence(0.965), RULES).release


def test_measurements_that_cannot_be_compared_are_refused():
    with pytest.raises(Refused, match="same leaves"):
        decide(evidence(), evidence(protocol="other"), RULES)
    good = evidence()
    for scores in (
        np.where(good.scores > 0.98, np.nan, good.scores),
        good.scores + 0.5,
        good.scores[:, :-1],
        good.scores[:-1],
    ):
        with pytest.raises(Refused):
            Evidence("r", "p", good.leaves, good.labels, scores)
    with pytest.raises(Refused, match="every class"):
        Evidence("r", "p", good.leaves, np.zeros_like(good.labels), good.scores)


@given(st.integers(0, 2**32 - 1), st.integers(1, 200))
@settings(max_examples=30, deadline=None)
def test_two_measurements_with_other_classes_are_never_compared(seed, count):
    """The classes of some leaves are exchanged, which keeps the number of leaves of each class."""
    rng = np.random.default_rng(seed)
    labels = LABELS.copy()
    chosen = rng.choice(len(labels), count + 1, replace=False)
    labels[chosen] = labels[np.roll(chosen, 1)]
    if np.array_equal(labels, LABELS):
        return
    with pytest.raises(Refused, match="different classes"):
        decide(evidence(0.985, labels=labels), evidence(0.965), RULES)


def test_repeated_proposals_need_more_evidence_and_never_spend_more_than_alpha():
    needed = [evidence_needed(RULES, k) for k in range(1, 2001)]
    assert needed[0] == 2 / RULES["alpha"]
    assert np.all(np.diff(needed) > 0)
    # the k-th proposal can be compared with each of the k - 1 models before it
    assert sum(max(1, k - 1) / n for k, n in enumerate(needed, 1)) < RULES["alpha"]
    assert decide(evidence(0.985), evidence(0.965), RULES, 2).release
    assert not decide(evidence(0.985), evidence(0.965), RULES, 10**6).release
    # with 38 healthy leaves, a third proposal cannot prove a loss of less than 15 points, whatever its scores
    assert decide(evidence(1.0), evidence(0.965), RULES, 3).failed == ["recall, healthy: loses less than 15%"]


def test_evidence_survives_a_round_trip(tmp_path):
    evidence().save(tmp_path / "e.npz")
    again = Evidence.load(tmp_path / "e.npz")
    assert again.recipe == "r"
    np.testing.assert_array_equal(again.scores, evidence().scores)
    (tmp_path / "e.npz").write_bytes(b"not an archive")
    with pytest.raises(Refused):
        Evidence.load(tmp_path / "e.npz")


# Registry ---------------------------------------------------------------------------------------


def make_bundle(folder, name, recipe="r", **changes):
    folder = Path(folder) / f"bundle-{name}"
    folder.mkdir(parents=True, exist_ok=True)
    for file in FILES:
        (folder / file).write_bytes(f"{name} {file}".encode())
    info = {"recipe": recipe, "others": {}, "manifest_sha256": checksum(MANIFEST), "test_card": [0, 0, 1]} | changes
    info["sha256"] = {f: checksum(folder / f) for f in FILES}
    (folder / "bundle.json").write_text(json.dumps({"version": identity(info), **info}))
    return folder


def version(bundle):
    return json.loads((bundle / "bundle.json").read_text())["version"]


@pytest.fixture
def registry(tmp_path):
    return Registry(tmp_path / "registry", tmp_path / ".env")


def test_release_reject_and_rollback(registry, tmp_path):
    first, second, third = (make_bundle(tmp_path, name) for name in "123")
    assert registry.state().served is None
    with pytest.raises(Refused, match="no earlier model"):
        registry.rollback("nothing to undo")
    assert registry.propose(first, evidence(0.965), RULES).release
    assert not registry.propose(second, evidence(0.965), RULES).release
    assert registry.state().served == version(first)
    assert registry.propose(third, evidence(0.985), RULES | {"loss": RULES["loss"] | {"recall, healthy": 0.3}}).release
    assert (tmp_path / ".env").read_text() == f"MODEL={version(third)}\nSCOPE=laboratory\n"
    assert registry.rollback("complaints from users") == version(first)
    assert (tmp_path / ".env").read_text() == f"MODEL={version(first)}\nSCOPE=laboratory\n"
    with pytest.raises(Refused, match="withdrawn"):
        registry.propose(third, evidence(0.985), RULES)
    events = registry.events()
    assert [e["action"] for e in events] == ["release", "reject", "release", "rollback"]
    assert [e.get("proposal") for e in events] == [1, 2, 3, None]


def test_refusals_change_nothing(registry, tmp_path):
    first = make_bundle(tmp_path, 1)
    registry.propose(first, evidence(0.965), RULES)
    before = registry.history.read_bytes()

    def refused(bundle, proof, reason):
        with pytest.raises(Refused, match=reason):
            registry.propose(bundle, proof, RULES)
        assert registry.history.read_bytes() == before
        assert registry.state().served == version(first)

    refused(first, evidence(0.985), "already served")
    refused(make_bundle(tmp_path, 2, recipe="other"), evidence(0.985), "another training recipe")
    refused(make_bundle(tmp_path, 2), evidence(0.985, protocol="q"), "another protocol")
    refused(make_bundle(tmp_path, 2, manifest_sha256="x"), evidence(0.985), "differ from the manifest")
    refused(make_bundle(tmp_path, 2), evidence(0.985, labels=np.roll(LABELS, 1)), "differ from the manifest")
    changed = make_bundle(tmp_path, 3)
    (changed / "classifier.npz").write_bytes(b"changed")
    refused(changed, evidence(0.985), "checksum")
    renamed = make_bundle(tmp_path, 3)
    text = (renamed / "bundle.json").read_text()
    (renamed / "bundle.json").write_text(text.replace(version(renamed), "0123456789ab"))
    refused(renamed, evidence(0.985), "calls itself")
    (registry.folder / "lock").touch()
    refused(make_bundle(tmp_path, 4), evidence(0.985), "Another release is running")
    (registry.folder / "lock").unlink()
    (proof,) = (registry.folder / "evidence").glob("*.npz")
    kept = proof.read_bytes()
    evidence(0.5).save(proof)
    refused(make_bundle(tmp_path, 5), evidence(0.985), "stored evidence")
    proof.write_bytes(kept)
    (registry.bundle(version(first)) / "classifier.npz").write_bytes(b"changed")
    refused(make_bundle(tmp_path, 5), evidence(0.985), "damaged")


def test_a_rollback_refuses_a_copy_that_is_another_model(registry, tmp_path):
    """The copy is sound in itself, and only its name gives it away."""
    a, b = make_bundle(tmp_path, "a"), make_bundle(tmp_path, "b")
    registry.propose(a, evidence(0.965), RULES)
    registry.propose(b, evidence(0.985), RULES)
    before, stored = registry.history.read_bytes(), registry.bundle(version(a))
    shutil.rmtree(stored)
    shutil.copytree(registry.bundle(version(b)), stored)
    with pytest.raises(Refused, match=f"is model {version(b)}"):
        registry.rollback("test")
    # the stored answer to the test image is not part of the name, and the history still knows it
    shutil.rmtree(stored)
    shutil.copytree(make_bundle(tmp_path, "a", test_card=[1, 0, 0]), stored)
    assert version(stored) == version(a)
    with pytest.raises(Refused, match="not the one that was released"):
        registry.rollback("test")
    assert registry.history.read_bytes() == before
    assert registry.state().served == version(b)


def test_an_edited_history_is_noticed(registry, tmp_path):
    first, second = make_bundle(tmp_path, 1), make_bundle(tmp_path, 2)
    registry.propose(first, evidence(0.965), RULES)
    registry.propose(second, evidence(0.985), RULES)
    lines = registry.history.read_text().splitlines()
    for damaged in (
        [lines[0].replace(version(first), "x"), lines[1]],  # edited
        [lines[0], lines[1].replace(version(second), "x")],  # edited last line
        [lines[1]],  # first line lost
        [lines[0], lines[1][:-5]],  # cut off
        [lines[0]],  # last line lost, which leaves a sound chain
        [],
    ):
        registry.history.write_text("".join(line + "\n" for line in damaged))
        with pytest.raises(Refused):
            registry.state()
    registry.history.write_text("".join(line + "\n" for line in lines))
    registry.checkpoint.unlink()
    with pytest.raises(Refused, match="checkpoint"):
        registry.state()
    registry.mark(registry.chain())
    assert registry.state().served == version(second)


def test_an_unreachable_registry_is_refused(tmp_path):
    (tmp_path / "file").write_text("")
    with pytest.raises(Refused):
        Registry(tmp_path / "file", tmp_path / ".env").propose(make_bundle(tmp_path, 1), evidence(), RULES)


def test_command_line(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(release, "REGISTRY", tmp_path / "registry")
    monkeypatch.setattr(release, "ROOT", tmp_path)
    defaults = (tmp_path / "registry", tmp_path / ".env", *release.Registry.__init__.__defaults__[2:])
    monkeypatch.setattr(release.Registry.__init__, "__defaults__", defaults)
    evidence().save(tmp_path / "e.npz")
    propose = ["propose", "--bundle", str(make_bundle(tmp_path, 1)), "--evidence", str(tmp_path / "e.npz")]
    assert main(["rollback", "--reason", "x"]) == 2
    assert main(propose) == 0
    assert main(propose) == 2
    propose[2] = str(make_bundle(tmp_path, 2))
    assert main(propose) == 1
    assert main(["status"]) == 0
    assert capsys.readouterr().out.strip().endswith(f"serving {version(tmp_path / 'bundle-1')}")
    (tmp_path / ".release-checkpoint").unlink()
    assert main(["status"]) == 2
    assert main(["status", "--accept-history"]) == 0
    assert main(["status"]) == 0


class RegistryMachine(RuleBasedStateMachine):
    """Random sequences of releases, rejections, rollbacks and disk errors, compared with a simple model."""

    def __init__(self):
        super().__init__()
        self.folder = tempfile.TemporaryDirectory()
        self.registry = Registry(Path(self.folder.name) / "registry", Path(self.folder.name) / ".env")
        self.served, self.withdrawn, self.lines, self.count = [], set(), [], 0
        self.decide, self.replace = release.decide, os.replace

    def teardown(self):
        release.decide, os.replace = self.decide, self.replace
        self.folder.cleanup()

    def propose(self, accept):
        release.decide = lambda *_: Decision(accept, [])
        self.count += 1
        bundle = make_bundle(self.folder.name, self.count)
        self.latest = version(bundle)
        self.registry.propose(bundle, evidence(), RULES)

    @rule()
    def release(self):
        self.propose(True)
        self.served.append(self.latest)

    @rule()
    def reject(self):
        self.propose(False)

    @precondition(lambda self: len(self.served) > 1)
    @rule()
    def rollback(self):
        self.registry.rollback("test")
        self.withdrawn.add(self.served.pop())

    @precondition(lambda self: len(self.served) > 1)
    @rule()
    def swapped_copy(self):
        """Somebody puts the files of the served model in the place of the earlier one."""
        stored = self.registry.bundle(self.served[-2])
        aside = stored.with_name("aside")
        os.rename(stored, aside)
        shutil.copytree(self.registry.bundle(self.served[-1]), stored)
        with pytest.raises(Refused):
            self.registry.rollback("test")
        shutil.rmtree(stored)
        os.rename(aside, stored)

    @precondition(lambda self: self.lines)
    @rule(count=st.integers(1, 3))
    def cut_history(self, count):
        """Somebody removes the last lines."""
        text = self.registry.history.read_text()
        self.registry.history.write_text("".join(text.splitlines(keepends=True)[:-count]))
        with pytest.raises(Refused):
            self.registry.state()
        self.registry.history.write_text(text)

    @rule(accept=st.booleans(), writes=st.integers(0, 5))
    def disk_error(self, accept, writes):
        """The disk fails after some writes. The history then holds the whole decision or none of it."""

        def failing(source, target):
            nonlocal writes
            if writes == 0:
                raise OSError("no space left on device")
            writes -= 1
            self.replace(source, target)

        os.replace = failing
        done = False
        try:
            self.propose(accept)
            done = True
        except Refused:
            pass
        finally:
            os.replace = self.replace
        recorded = len(self.registry.events()) > len(self.lines)
        assert recorded or not done
        if recorded and accept:
            self.served.append(self.latest)
        self.registry.point()  # what the next command does

    @invariant()
    def history_and_pointer_agree(self):
        state = self.registry.state()
        assert state.served == (self.served[-1] if self.served else None)
        assert state.withdrawn == {(model, "laboratory") for model in self.withdrawn}
        assert not self.withdrawn & set(self.served)
        if self.served:
            self.registry.verify(state.served)
            self.registry.evidence(state.served)
            assert self.registry.pointer.read_text() == f"MODEL={state.served}\nSCOPE=laboratory\n"
            assert json.loads(self.registry.clearance.read_text())["model"] == state.served
        lines = [json.dumps(e) for e in self.registry.events()]
        assert lines[: len(self.lines)] == self.lines, "The history changed instead of growing."
        self.lines = lines


TestRegistryMachine = RegistryMachine.TestCase
TestRegistryMachine.settings = settings(max_examples=40, stateful_step_count=15, deadline=None)
