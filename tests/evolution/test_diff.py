"""Tests for DiffEngine: contract_diff and behavioral_diff.

Covers all six ECM dimensions for contract diff and all regression types
for behavioral diff, plus aggregation thresholds.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import pytest

from aeros.evolution.diff import DiffEngine
from aeros.evolution.types import (
    BehavioralDiffStatus,
    ChangeType,
    ShadowRunResult,
)
from aeros.governance.contracts.model import (
    BehavioralAssumption,
    ECMContract,
    FunctionalSignature,
    PermissionBoundary,
    RecoverySemantics,
    ResourceRequirement,
    VersionCompatibility,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def base_contract(
    name: str = "test-ecm",
    version: str = "1.0.0",
    **overrides: Any,
) -> ECMContract:
    """Build a minimal ECMContract with sensible defaults."""
    defaults: dict[str, Any] = {
        "functional": FunctionalSignature(skills=("skill_a", "skill_b")),
        "behavioral": BehavioralAssumption(
            preconditions=("pre_a",),
            postconditions=("post_a",),
            invariants=("inv_a",),
        ),
        "resources": ResourceRequirement(cpu="low", memory_mb=256),
        "permissions": PermissionBoundary(allowed_ops=("read",)),
        "recovery": RecoverySemantics(failure_modes=("timeout",)),
        "compatibility": VersionCompatibility(compatible_range=">=1.0.0"),
    }
    defaults.update(overrides)
    return ECMContract(name=name, version=version, **defaults)


def shadow_result(
    run_id: str,
    skill: str = "skill_a",
    old_output: dict[str, Any] | None = None,
    new_output: dict[str, Any] | None = None,
) -> ShadowRunResult:
    """Build a ShadowRunResult with optional output dicts."""
    return ShadowRunResult(
        run_id=run_id,
        skill=skill,
        old_output=old_output or {},
        new_output=new_output or {},
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def engine() -> DiffEngine:
    """Shared DiffEngine instance (stateless)."""
    return DiffEngine()


@pytest.fixture()
def old_contract() -> ECMContract:
    return base_contract(version="1.0.0")


# ---------------------------------------------------------------------------
# Contract diff — identical contracts
# ---------------------------------------------------------------------------


class TestContractDiffIdentical:
    def test_identical_contracts_produce_none_change(
        self, engine: DiffEngine, old_contract: ECMContract
    ) -> None:
        """Identical contracts must yield ChangeType.NONE with no diffs."""
        result = engine.contract_diff(old_contract, old_contract)
        assert result.change_type == ChangeType.NONE
        assert result.changed_dimensions == ()
        assert result.breaking_changes == ()
        assert result.additions == ()
        assert result.removals == ()

    def test_result_ecm_id_and_versions(
        self, engine: DiffEngine, old_contract: ECMContract
    ) -> None:
        """ecm_id and versions must reflect new contract metadata."""
        new = base_contract(name="test-ecm", version="1.0.1")
        result = engine.contract_diff(old_contract, new)
        assert result.ecm_id == "test-ecm"
        assert result.old_version == "1.0.0"
        assert result.new_version == "1.0.1"


# ---------------------------------------------------------------------------
# Contract diff — FunctionalSignature
# ---------------------------------------------------------------------------


class TestContractDiffFunctional:
    def test_added_skill_is_minor(self, engine: DiffEngine, old_contract: ECMContract) -> None:
        """Adding a skill should produce MINOR change with skill in additions."""
        new = base_contract(
            version="1.1.0",
            functional=FunctionalSignature(skills=("skill_a", "skill_b", "skill_c")),
        )
        result = engine.contract_diff(old_contract, new)
        assert result.change_type == ChangeType.MINOR
        assert "functional" in result.changed_dimensions
        assert "skill_c" in result.additions

    def test_removed_skill_is_major_with_breaking(
        self, engine: DiffEngine, old_contract: ECMContract
    ) -> None:
        """Removing a skill is a breaking change → MAJOR."""
        new = base_contract(
            version="2.0.0",
            functional=FunctionalSignature(skills=("skill_a",)),
        )
        result = engine.contract_diff(old_contract, new)
        assert result.change_type == ChangeType.MAJOR
        assert "functional" in result.changed_dimensions
        assert any("skill_b" in bc for bc in result.breaking_changes)
        assert "skill_b" in result.removals

    def test_removed_skill_overrides_added_skill_to_major(
        self, engine: DiffEngine, old_contract: ECMContract
    ) -> None:
        """MAJOR wins even when a skill is also added in the same diff."""
        new = base_contract(
            version="2.0.0",
            functional=FunctionalSignature(skills=("skill_c",)),
        )
        result = engine.contract_diff(old_contract, new)
        assert result.change_type == ChangeType.MAJOR


# ---------------------------------------------------------------------------
# Contract diff — BehavioralAssumption
# ---------------------------------------------------------------------------


class TestContractDiffBehavioral:
    def test_precondition_changed_is_major(
        self, engine: DiffEngine, old_contract: ECMContract
    ) -> None:
        """Changing preconditions is a breaking contract change → MAJOR."""
        new = base_contract(
            version="2.0.0",
            behavioral=BehavioralAssumption(
                preconditions=("pre_b",),
                postconditions=("post_a",),
                invariants=("inv_a",),
            ),
        )
        result = engine.contract_diff(old_contract, new)
        assert result.change_type == ChangeType.MAJOR
        assert "behavioral" in result.changed_dimensions
        assert any("precondition" in bc for bc in result.breaking_changes)


# ---------------------------------------------------------------------------
# Contract diff — ResourceRequirement
# ---------------------------------------------------------------------------


class TestContractDiffResources:
    def test_cpu_increase_is_major(self, engine: DiffEngine, old_contract: ECMContract) -> None:
        """Increasing CPU tier (low → high) is a MAJOR breaking change."""
        new = base_contract(
            version="2.0.0",
            resources=ResourceRequirement(cpu="high", memory_mb=256),
        )
        result = engine.contract_diff(old_contract, new)
        assert result.change_type == ChangeType.MAJOR
        assert "resources" in result.changed_dimensions
        assert any("cpu" in bc for bc in result.breaking_changes)

    def test_cpu_decrease_is_minor(self, engine: DiffEngine) -> None:
        """Decreasing CPU tier (high → low) is a MINOR (non-breaking) change."""
        old = base_contract(
            version="1.0.0",
            resources=ResourceRequirement(cpu="high", memory_mb=256),
        )
        new = base_contract(
            version="1.1.0",
            resources=ResourceRequirement(cpu="low", memory_mb=256),
        )
        result = engine.contract_diff(old, new)
        assert result.change_type == ChangeType.MINOR
        # No breaking changes for a decrease
        assert not any("cpu" in bc for bc in result.breaking_changes)

    def test_memory_increase_is_major(self, engine: DiffEngine, old_contract: ECMContract) -> None:
        """Increasing memory requirement is MAJOR."""
        new = base_contract(
            version="2.0.0",
            resources=ResourceRequirement(cpu="low", memory_mb=1024),
        )
        result = engine.contract_diff(old_contract, new)
        assert result.change_type == ChangeType.MAJOR


# ---------------------------------------------------------------------------
# Contract diff — PermissionBoundary
# ---------------------------------------------------------------------------


class TestContractDiffPermissions:
    def test_permission_expansion_is_major(
        self, engine: DiffEngine, old_contract: ECMContract
    ) -> None:
        """Expanding allowed operations is a security-sensitive MAJOR change."""
        new = base_contract(
            version="2.0.0",
            permissions=PermissionBoundary(allowed_ops=("read", "write", "execute")),
        )
        result = engine.contract_diff(old_contract, new)
        assert result.change_type == ChangeType.MAJOR
        assert "permissions" in result.changed_dimensions
        assert any("permission expansion" in bc for bc in result.breaking_changes)

    def test_permission_reduction_is_minor(self, engine: DiffEngine) -> None:
        """Reducing allowed operations is MINOR (non-breaking)."""
        old = base_contract(
            version="1.0.0",
            permissions=PermissionBoundary(allowed_ops=("read", "write")),
        )
        new = base_contract(
            version="1.1.0",
            permissions=PermissionBoundary(allowed_ops=("read",)),
        )
        result = engine.contract_diff(old, new)
        assert result.change_type == ChangeType.MINOR
        assert not any("expansion" in bc for bc in result.breaking_changes)


# ---------------------------------------------------------------------------
# Contract diff — RecoverySemantics
# ---------------------------------------------------------------------------


class TestContractDiffRecovery:
    def test_recovery_change_is_minor(self, engine: DiffEngine, old_contract: ECMContract) -> None:
        """Changing recovery semantics should produce MINOR change."""
        new = base_contract(
            version="1.1.0",
            recovery=RecoverySemantics(
                failure_modes=("crash",),
                recovery_strategies=("restart",),
            ),
        )
        result = engine.contract_diff(old_contract, new)
        assert result.change_type == ChangeType.MINOR
        assert "recovery" in result.changed_dimensions


# ---------------------------------------------------------------------------
# Contract diff — no significant change (PATCH / NONE)
# ---------------------------------------------------------------------------


class TestContractDiffPatch:
    def test_only_version_bump_produces_none(
        self, engine: DiffEngine, old_contract: ECMContract
    ) -> None:
        """A version bump with no dimension changes yields NONE."""
        new = base_contract(version="1.0.1")  # same everything, different version string
        result = engine.contract_diff(old_contract, new)
        assert result.change_type == ChangeType.NONE

    def test_compatibility_change_is_minor(
        self, engine: DiffEngine, old_contract: ECMContract
    ) -> None:
        """Changing the compatible_range alone is MINOR."""
        new = base_contract(
            version="1.1.0",
            compatibility=VersionCompatibility(compatible_range=">=1.1.0"),
        )
        result = engine.contract_diff(old_contract, new)
        assert result.change_type == ChangeType.MINOR
        assert "compatibility" in result.changed_dimensions


# ---------------------------------------------------------------------------
# Contract diff — frozen dataclass
# ---------------------------------------------------------------------------


class TestContractDiffFrozen:
    def test_contract_diff_result_is_frozen(
        self, engine: DiffEngine, old_contract: ECMContract
    ) -> None:
        """ContractDiff must be immutable (frozen dataclass)."""
        result = engine.contract_diff(old_contract, old_contract)
        with pytest.raises((dataclasses.FrozenInstanceError, AttributeError)):
            result.change_type = ChangeType.MAJOR  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Behavioral diff — clean runs
# ---------------------------------------------------------------------------


class TestBehavioralDiffClean:
    def test_identical_outputs_clean_no_regressions(self, engine: DiffEngine) -> None:
        """Identical old/new outputs must yield CLEAN with zero regressions."""
        results = (
            shadow_result("r1", old_output={"x": 1, "y": "ok"}, new_output={"x": 1, "y": "ok"}),
            shadow_result("r2", old_output={"x": 2}, new_output={"x": 2}),
        )
        report = engine.behavioral_diff(results)
        assert report.status == BehavioralDiffStatus.CLEAN
        assert report.regression_count == 0
        assert report.regression_rate == pytest.approx(0.0)
        assert report.regressions == ()

    def test_extra_field_in_new_is_not_a_regression(self, engine: DiffEngine) -> None:
        """New output with additional fields must NOT be flagged as a regression."""
        results = (
            shadow_result(
                "r1",
                old_output={"x": 1},
                new_output={"x": 1, "extra": "bonus"},
            ),
        )
        report = engine.behavioral_diff(results)
        assert report.regression_count == 0
        assert report.status == BehavioralDiffStatus.CLEAN

    def test_empty_shadow_results_returns_clean(self, engine: DiffEngine) -> None:
        """Zero shadow runs must yield CLEAN with rate 0.0 (no division by zero)."""
        report = engine.behavioral_diff(())
        assert report.total_runs == 0
        assert report.regression_rate == pytest.approx(0.0)
        assert report.status == BehavioralDiffStatus.CLEAN


# ---------------------------------------------------------------------------
# Behavioral diff — regression types
# ---------------------------------------------------------------------------


class TestBehavioralDiffRegressionTypes:
    def test_value_change_detected(self, engine: DiffEngine) -> None:
        """A field with a different value between old and new is value_change."""
        results = (shadow_result("r1", old_output={"score": 10}, new_output={"score": 99}),)
        report = engine.behavioral_diff(results)
        assert report.regression_count == 1
        reg = report.regressions[0]
        assert reg.regression_type == "value_change"
        assert reg.field_path == "score"
        assert reg.old_value == 10
        assert reg.new_value == 99

    def test_type_change_detected(self, engine: DiffEngine) -> None:
        """A field whose type changed between versions is type_change."""
        results = (shadow_result("r1", old_output={"val": 42}, new_output={"val": "42"}),)
        report = engine.behavioral_diff(results)
        assert report.regression_count == 1
        reg = report.regressions[0]
        assert reg.regression_type == "type_change"
        assert reg.field_path == "val"

    def test_missing_field_detected(self, engine: DiffEngine) -> None:
        """A field present in old but absent in new is missing_field."""
        results = (shadow_result("r1", old_output={"a": 1, "b": 2}, new_output={"a": 1}),)
        report = engine.behavioral_diff(results)
        assert report.regression_count == 1
        reg = report.regressions[0]
        assert reg.regression_type == "missing_field"
        assert reg.field_path == "b"
        assert reg.old_value == 2
        assert reg.new_value is None


# ---------------------------------------------------------------------------
# Behavioral diff — status thresholds
# ---------------------------------------------------------------------------


class TestBehavioralDiffThresholds:
    def _make_runs(self, total: int, bad: int) -> tuple[ShadowRunResult, ...]:
        """Create *total* shadow runs where *bad* of them have a value_change."""
        runs: list[ShadowRunResult] = []
        for i in range(total):
            if i < bad:
                runs.append(shadow_result(f"r{i}", old_output={"x": 0}, new_output={"x": 1}))
            else:
                runs.append(shadow_result(f"r{i}", old_output={"x": 0}, new_output={"x": 0}))
        return tuple(runs)

    def test_rate_above_20pct_is_critical(self, engine: DiffEngine) -> None:
        """regression_rate > 20% must yield CRITICAL status."""
        # 3 out of 10 runs regressed = 30%
        report = engine.behavioral_diff(self._make_runs(10, 3))
        assert report.status == BehavioralDiffStatus.CRITICAL
        assert report.regression_rate > 0.20

    def test_rate_between_5_and_20pct_is_degraded(self, engine: DiffEngine) -> None:
        """regression_rate 5–20% must yield DEGRADED status."""
        # 1 out of 10 runs regressed = 10%
        report = engine.behavioral_diff(self._make_runs(10, 1))
        assert report.status == BehavioralDiffStatus.DEGRADED
        assert 0.05 < report.regression_rate <= 0.20

    def test_rate_at_or_below_5pct_is_clean(self, engine: DiffEngine) -> None:
        """regression_rate <= 5% must yield CLEAN status."""
        # 0 out of 20 runs regressed = 0%
        report = engine.behavioral_diff(self._make_runs(20, 0))
        assert report.status == BehavioralDiffStatus.CLEAN
        assert report.regression_rate <= 0.05

    def test_total_runs_and_regression_count_correct(self, engine: DiffEngine) -> None:
        """total_runs and regression_count must reflect actual run counts."""
        report = engine.behavioral_diff(self._make_runs(10, 4))
        assert report.total_runs == 10
        assert report.regression_count == 4

    def test_behavioral_diff_report_is_frozen(self, engine: DiffEngine) -> None:
        """BehavioralDiffReport must be immutable (frozen dataclass)."""
        report = engine.behavioral_diff(())
        with pytest.raises((dataclasses.FrozenInstanceError, AttributeError)):
            report.status = BehavioralDiffStatus.CRITICAL  # type: ignore[misc]
