"""Tests for EnvPolicyRegistry."""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from bridge.app.aeros.env_policy import EnvPolicy, EnvPolicyRegistry
from bridge.tests._helpers import make_intent


def _write_yaml(tmp_path: Path, content: str) -> Path:
    target = tmp_path / "env_policies.yaml"
    target.write_text(textwrap.dedent(content), encoding="utf-8")
    return target


def test_default_yaml_loads_four_environments() -> None:
    """The shipped bridge/configs/env_policies.yaml has the four standard environments."""
    registry = EnvPolicyRegistry.from_yaml()
    names = registry.names()
    assert {"sim_relaxed", "real_restricted", "human_shared", "test_audit"}.issubset(set(names))


def test_human_shared_is_most_restrictive() -> None:
    """human_shared must be the strictest of the four canonical environments."""
    registry = EnvPolicyRegistry.from_yaml()
    sim = registry.get("sim_relaxed")
    human = registry.get("human_shared")

    assert human.max_speed_mult < sim.max_speed_mult
    assert human.max_force_mult < sim.max_force_mult
    assert human.approval_required is True
    assert sim.approval_required is False
    assert human.watcher_sensitivity > sim.watcher_sensitivity
    assert human.max_retries < sim.max_retries
    assert "zone_b" in human.forbidden_zones


def test_scale_speed_and_force_apply_multipliers() -> None:
    policy = EnvPolicy(
        name="test",
        description="",
        max_speed_mult=0.4,
        max_force_mult=0.5,
        approval_required=True,
        max_retries=1,
        watcher_sensitivity=0.9,
        forbidden_zones=("zone_b",),
    )
    assert policy.scale_speed(1.0) == pytest.approx(0.4)
    assert policy.scale_force(50.0) == pytest.approx(25.0)


def test_unknown_env_falls_back_to_default(tmp_path: Path, caplog) -> None:
    """Asking for an env that isn't declared returns the YAML default and logs a warning."""
    yaml_path = _write_yaml(
        tmp_path,
        """
        environments:
          sim_relaxed:
            description: "Simulation"
            max_speed_mult: 1.0
            max_force_mult: 1.0
            approval_required: false
            max_retries: 5
            watcher_sensitivity: 0.3
            forbidden_zones: []
        default_environment: sim_relaxed
        """,
    )
    registry = EnvPolicyRegistry.from_yaml(yaml_path)
    with caplog.at_level("WARNING"):
        policy = registry.get("not_a_real_env")
    assert policy.name == "sim_relaxed"
    assert any("Unknown environment" in record.message for record in caplog.records)


def test_resolve_for_intent_uses_world_state_environment() -> None:
    """An intent with world_state_snapshot.environment picks the named env."""
    registry = EnvPolicyRegistry.from_yaml()
    intent = make_intent(
        ["manipulation.grasp"],
        risk_level="medium",
        extra_context={"environment": "human_shared"},
    )
    policy = registry.resolve_for_intent(intent)
    assert policy.name == "human_shared"
    assert policy.approval_required is True


def test_resolve_for_intent_falls_back_to_default_when_unset() -> None:
    """An intent with no environment hint resolves to the YAML default."""
    registry = EnvPolicyRegistry.from_yaml()
    intent = make_intent(["manipulation.grasp"])
    policy = registry.resolve_for_intent(intent)
    assert policy.name == registry.default_environment


def test_missing_yaml_file_uses_hardcoded_fallback(tmp_path: Path, caplog) -> None:
    """If the YAML doesn't exist at the given path we still get a working registry."""
    non_existent = tmp_path / "missing.yaml"
    with caplog.at_level("WARNING"):
        registry = EnvPolicyRegistry.from_yaml(non_existent)
    fallback = registry.get(None)
    assert fallback.max_speed_mult == 1.0
    assert fallback.approval_required is False
    assert any("not found" in record.message for record in caplog.records)
