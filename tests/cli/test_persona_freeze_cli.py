"""``aeros agent freeze-persona`` / ``unfreeze-persona``.

HR-5 acceptance: the freeze CLI flips a flag in
``bridge/configs/runtime_state.json`` that the resolver consults via the
``frozen=`` keyword. Tests drive ``cmd_freeze_persona`` /
``cmd_unfreeze_persona`` directly with ``argparse.Namespace`` (same
pattern as ``test_persona_review_cli.py``) and confirm the resolver
sees the flip on the next call.
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from pathlib import Path

from aeros.cli import agent as agent_cli
from aeros.runtime.persona_adaptive import PersonaAdaptive
from aeros.runtime.persona_core import PersonaCore
from aeros.runtime.persona_event import PersonaAdaptiveEvent
from aeros.runtime.persona_governance import RuntimeStateFile
from aeros.runtime.persona_resolver import effective_persona


def _ns(**kwargs: object) -> argparse.Namespace:
    defaults: dict[str, object] = {
        "runtime_state": None,
        "identity_hash": None,
    }
    defaults.update(kwargs)
    return argparse.Namespace(**defaults)


def _evt() -> PersonaAdaptiveEvent:
    return PersonaAdaptiveEvent(
        kind="skill_confidence_decrease",
        capability="manipulation.grasp",
        delta={"magnitude": 0.1},
        triggering_cause_ids=["c1"],
        operator_signature=None,
        timestamp=datetime(2026, 5, 4, tzinfo=UTC),
    )


def test_freeze_persona_writes_flag(tmp_path: Path, capsys) -> None:
    state_path = tmp_path / "runtime_state.json"
    rc = agent_cli.cmd_freeze_persona(_ns(runtime_state=str(state_path)))
    assert rc == 0
    rs = RuntimeStateFile(state_path)
    assert rs.is_persona_frozen() is True


def test_unfreeze_persona_clears_flag(tmp_path: Path) -> None:
    state_path = tmp_path / "runtime_state.json"
    RuntimeStateFile(state_path).set_persona_freeze(True)
    rc = agent_cli.cmd_unfreeze_persona(_ns(runtime_state=str(state_path)))
    assert rc == 0
    assert RuntimeStateFile(state_path).is_persona_frozen() is False


def test_freeze_persona_per_identity(tmp_path: Path) -> None:
    state_path = tmp_path / "runtime_state.json"
    rc = agent_cli.cmd_freeze_persona(_ns(runtime_state=str(state_path), identity_hash="agent-A"))
    assert rc == 0
    rs = RuntimeStateFile(state_path)
    assert rs.is_persona_frozen("agent-A") is True
    assert rs.is_persona_frozen("agent-B") is False


def test_freeze_then_unfreeze_round_trip_via_cli_HR5(tmp_path: Path) -> None:
    """HR-5 end-to-end: CLI freeze → resolver returns core-only → CLI
    unfreeze → resolver folds the same events.

    Drives the public CLI surface so a regression in the freeze flag
    parser, the runtime-state file path resolution, or the resolver's
    ``frozen=`` keyword would all surface here.
    """
    state_path = tmp_path / "runtime_state.json"
    core = PersonaCore(name="hr5", risk_appetite="balanced")
    events = [_evt()]

    # Freeze via CLI; resolver must drop to core-only.
    agent_cli.cmd_freeze_persona(_ns(runtime_state=str(state_path)))
    frozen = RuntimeStateFile(state_path).is_persona_frozen()
    assert frozen is True
    profile_frozen = effective_persona(core, events, frozen=frozen)
    assert profile_frozen.adaptive == PersonaAdaptive()

    # Unfreeze via CLI; resolver folds the events back in.
    agent_cli.cmd_unfreeze_persona(_ns(runtime_state=str(state_path)))
    unfrozen = RuntimeStateFile(state_path).is_persona_frozen()
    assert unfrozen is False
    profile_thawed = effective_persona(core, events, frozen=unfrozen)
    assert profile_thawed.adaptive.skill_confidence == {"manipulation.grasp": 0.9}


def test_freeze_persona_argparse_wiring() -> None:
    """Ensure the subcommand is registered and dispatches correctly.

    Builds the same parser ``aeros`` builds via ``register_agent_commands``
    and asserts the ``freeze-persona`` subcommand exists with the
    documented flags. Catches typos in the subparser block that
    integration tests would only catch when invoked from the shell.
    """
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command")
    agent_cli.register_agent_commands(sub)

    args = parser.parse_args(
        ["agent", "freeze-persona", "--runtime-state", "/tmp/x.json", "--identity-hash", "abc"]
    )
    assert args.func is agent_cli.cmd_freeze_persona
    assert args.runtime_state == "/tmp/x.json"
    assert args.identity_hash == "abc"

    args2 = parser.parse_args(["agent", "unfreeze-persona"])
    assert args2.func is agent_cli.cmd_unfreeze_persona
