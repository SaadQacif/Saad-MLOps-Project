"""The release rules and the registry, including interrupted and damaged states."""

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pytest
from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, precondition, rule

from potato_leaf import CLASSES, release
from potato_leaf.config import load_params
from potato_leaf.predict import FILES, checksum
from potato_leaf.release import CONDITIONS, Decision, Evidence, Refused, Registry, decide, main

RULES = load_params()["release"]
LABELS = np.repeat([0, 1, 2], [250, 250, 38])


def evidence(level=0.97, protocol="p", recipe="r", **changes):
    """Scores near `level`, with chosen classes or conditions set to another level."""
    rng = np.random.default_rng(0)
    scores = np.full((len(LABELS), len(CONDITIONS)), float(level))
    scores += rng.choice([-0.02, 0.02], scores.shape)
    for name, value in changes.items():
        if name in CLASSES:
            scores[CLASSES.index(name) == LABELS] = value
        else:
            scores[:, CONDITIONS.index(name)] = value
    return Evidence(recipe, protocol, np.arange(len(LABELS)), LABELS, scores.clip(0, 1))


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
    assert outcome.failed == ["recall, healthy: loses less than 12%"]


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


def test_evidence_survives_a_round_trip(tmp_path):
    evidence().save(tmp_path / "e.npz")
    again = Evidence.load(tmp_path / "e.npz")
    assert again.recipe == "r"
    np.testing.assert_array_equal(again.scores, evidence().scores)
    (tmp_path / "e.npz").write_bytes(b"not an archive")
    with pytest.raises(Refused):
        Evidence.load(tmp_path / "e.npz")


# Registry ---------------------------------------------------------------------------------------


def make_bundle(folder, name, recipe="r"):
    folder = Path(folder) / f"bundle-{name}"
    folder.mkdir(parents=True, exist_ok=True)
    for file in FILES:
        (folder / file).write_bytes(f"{name} {file}".encode())
    info = {"version": f"model{name}", "recipe": recipe, "sha256": {f: checksum(folder / f) for f in FILES}}
    (folder / "bundle.json").write_text(json.dumps(info))
    return folder


@pytest.fixture
def registry(tmp_path):
    return Registry(tmp_path / "registry", tmp_path / ".env")


def test_release_reject_and_rollback(registry, tmp_path):
    assert registry.state().served is None
    with pytest.raises(Refused, match="no earlier model"):
        registry.rollback("nothing to undo")
    assert registry.propose(make_bundle(tmp_path, 1), evidence(0.965), RULES).release
    assert not registry.propose(make_bundle(tmp_path, 2), evidence(0.965), RULES).release
    assert registry.state().served == "model1"
    assert registry.propose(make_bundle(tmp_path, 3), evidence(0.985), RULES).release
    assert (tmp_path / ".env").read_text() == "MODEL=model3\n"
    assert registry.rollback("complaints from users") == "model1"
    assert (tmp_path / ".env").read_text() == "MODEL=model1\n"
    with pytest.raises(Refused, match="withdrawn"):
        registry.propose(make_bundle(tmp_path, 3), evidence(0.985), RULES)
    assert [e["action"] for e in registry.events()] == ["release", "reject", "release", "rollback"]


def test_refusals_change_nothing(registry, tmp_path):
    first = make_bundle(tmp_path, 1)
    registry.propose(first, evidence(0.965), RULES)
    before = registry.history.read_bytes()

    def refused(bundle, proof, reason):
        with pytest.raises(Refused, match=reason):
            registry.propose(bundle, proof, RULES)
        assert registry.history.read_bytes() == before
        assert registry.state().served == "model1"

    refused(first, evidence(0.985), "already served")
    refused(make_bundle(tmp_path, 2, recipe="other"), evidence(0.985), "another training recipe")
    refused(make_bundle(tmp_path, 2), evidence(0.985, protocol="q"), "same leaves")
    changed = make_bundle(tmp_path, 3)
    (changed / "head.npz").write_bytes(b"changed")
    refused(changed, evidence(0.985), "checksum")
    (registry.folder / "lock").touch()
    refused(make_bundle(tmp_path, 4), evidence(0.985), "Another release is running")
    (registry.folder / "lock").unlink()
    (proof,) = (registry.folder / "evidence").glob("*.npz")
    kept = proof.read_bytes()
    evidence(0.5).save(proof)
    refused(make_bundle(tmp_path, 5), evidence(0.985), "stored evidence")
    proof.write_bytes(kept)
    (registry.bundle("model1") / "head.npz").write_bytes(b"changed")
    refused(make_bundle(tmp_path, 5), evidence(0.985), "damaged")


def test_an_edited_history_is_noticed(registry, tmp_path):
    for name, level in ((1, 0.965), (2, 0.985)):
        registry.propose(make_bundle(tmp_path, name), evidence(level), RULES)
    lines = registry.history.read_text().splitlines()
    for damaged in (
        [lines[0].replace("model1", "model9"), lines[1]],  # edited
        [lines[0], lines[1].replace("model2", "model9")],  # edited last line
        [lines[1]],  # first line lost
        [lines[0], lines[1][:-5]],  # cut off
    ):
        registry.history.write_text("\n".join(damaged) + "\n")
        with pytest.raises(Refused):
            registry.state()


def test_an_unreachable_registry_is_refused(tmp_path):
    (tmp_path / "file").write_text("")
    with pytest.raises(Refused):
        Registry(tmp_path / "file", tmp_path / ".env").propose(make_bundle(tmp_path, 1), evidence(), RULES)


def test_command_line(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(release, "REGISTRY", tmp_path / "registry")
    monkeypatch.setattr(release, "ROOT", tmp_path)
    monkeypatch.setattr(release.Registry.__init__, "__defaults__", (tmp_path / "registry", tmp_path / ".env"))
    evidence().save(tmp_path / "e.npz")
    propose = ["propose", "--bundle", str(make_bundle(tmp_path, 1)), "--evidence", str(tmp_path / "e.npz")]
    assert main(["rollback", "--reason", "x"]) == 2
    assert main(propose) == 0
    assert main(propose) == 2
    propose[2] = str(make_bundle(tmp_path, 2))
    assert main(propose) == 1
    assert main(["status"]) == 0
    assert capsys.readouterr().out.strip().endswith("serving model1")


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
        self.registry.propose(make_bundle(self.folder.name, self.count), evidence(), RULES)

    @rule()
    def release(self):
        self.propose(True)
        self.served.append(f"model{self.count}")

    @rule()
    def reject(self):
        self.propose(False)

    @precondition(lambda self: len(self.served) > 1)
    @rule()
    def rollback(self):
        self.registry.rollback("test")
        self.withdrawn.add(self.served.pop())

    @rule(accept=st.booleans(), writes=st.integers(0, 3))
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
            self.served.append(f"model{self.count}")
        self.registry.point()  # what the next command does

    @invariant()
    def history_and_pointer_agree(self):
        state = self.registry.state()
        assert state.served == (self.served[-1] if self.served else None)
        assert state.withdrawn == self.withdrawn
        assert not self.withdrawn & set(self.served)
        if self.served:
            self.registry.verify(state.served)
            self.registry.evidence(state.served)
            assert self.registry.pointer.read_text() == f"MODEL={state.served}\n"
        lines = [json.dumps(e) for e in self.registry.events()]
        assert lines[: len(self.lines)] == self.lines, "The history changed instead of growing."
        self.lines = lines


TestRegistryMachine = RegistryMachine.TestCase
TestRegistryMachine.settings = settings(max_examples=40, stateful_step_count=15, deadline=None)
