"""Contract diff and behavioral diff engines.

DiffEngine provides two independent comparison capabilities:
- Structural (contract) diff: detects breaking changes in ECM schemas.
- Behavioral diff: analyses shadow-run outputs to quantify regressions.
"""

from __future__ import annotations

import logging
from typing import Any

from aeros.evolution.types import (
    BehavioralDiffReport,
    BehavioralDiffStatus,
    BehavioralRegression,
    ChangeType,
    ContractDiff,
    ShadowRunResult,
)
from aeros.governance.contracts.model import ECMContract

logger = logging.getLogger(__name__)

# Resource tier ordering for comparison (higher index = more demanding)
_CPU_TIERS: dict[str, int] = {"low": 0, "medium": 1, "high": 2}

# Thresholds for behavioral regression status classification
_CRITICAL_THRESHOLD = 0.20
_DEGRADED_THRESHOLD = 0.05


class DiffEngine:
    """Compute structural and behavioral differences between ECM versions.

    All methods are pure functions — no I/O, no mutable state.
    """

    def contract_diff(self, old: ECMContract, new: ECMContract) -> ContractDiff:
        """Return a ContractDiff describing schema changes from old to new.

        Inspects all six ECM dimensions and classifies each changed dimension
        as PATCH / MINOR / MAJOR. The highest severity across all dimensions
        becomes the overall change_type.
        """
        changes: list[str] = []
        breaking: list[str] = []
        additions: list[str] = []
        removals: list[str] = []
        max_change = ChangeType.NONE

        def _record_dimension(dim: str) -> None:
            """Add dimension to changes list if not already present."""
            if dim not in changes:
                changes.append(dim)

        def _bump(level: ChangeType) -> ChangeType:
            """Return the higher of two ChangeType values."""
            order = [ChangeType.NONE, ChangeType.PATCH, ChangeType.MINOR, ChangeType.MAJOR]
            return level if order.index(level) > order.index(max_change) else max_change

        # --- 1. FunctionalSignature ---
        old_skills = set(old.functional.skills)
        new_skills = set(new.functional.skills)
        removed_skills = old_skills - new_skills
        added_skills = new_skills - old_skills

        if removed_skills:
            _record_dimension("functional")
            breaking.extend(f"removed skill: {s}" for s in sorted(removed_skills))
            removals.extend(sorted(removed_skills))
            max_change = ChangeType.MAJOR
            logger.debug("contract_diff: removed skills %s → MAJOR", removed_skills)

        if added_skills:
            _record_dimension("functional")
            additions.extend(sorted(added_skills))
            max_change = _bump(ChangeType.MINOR)
            logger.debug("contract_diff: added skills %s → MINOR", added_skills)

        # inputs / outputs changes are also MINOR additions / MAJOR removals
        old_inputs = set(old.functional.inputs.keys())
        new_inputs = set(new.functional.inputs.keys())
        if old_inputs - new_inputs:
            _record_dimension("functional")
            breaking.extend(f"removed input: {k}" for k in sorted(old_inputs - new_inputs))
            removals.extend(sorted(old_inputs - new_inputs))
            max_change = ChangeType.MAJOR
        if new_inputs - old_inputs:
            _record_dimension("functional")
            additions.extend(sorted(new_inputs - old_inputs))
            max_change = _bump(ChangeType.MINOR)

        # --- 2. BehavioralAssumption ---
        if set(old.behavioral.preconditions) != set(new.behavioral.preconditions):
            _record_dimension("behavioral")
            breaking.append("preconditions changed")
            max_change = ChangeType.MAJOR
            logger.debug("contract_diff: preconditions changed → MAJOR")

        if set(old.behavioral.postconditions) != set(new.behavioral.postconditions):
            _record_dimension("behavioral")
            breaking.append("postconditions changed")
            max_change = ChangeType.MAJOR

        if set(old.behavioral.invariants) != set(new.behavioral.invariants):
            _record_dimension("behavioral")
            breaking.append("invariants changed")
            max_change = ChangeType.MAJOR

        # --- 3. ResourceRequirement ---
        old_cpu_tier = _CPU_TIERS.get(old.resources.cpu, 0)
        new_cpu_tier = _CPU_TIERS.get(new.resources.cpu, 0)
        if new_cpu_tier > old_cpu_tier:
            _record_dimension("resources")
            breaking.append(f"cpu increased: {old.resources.cpu} → {new.resources.cpu}")
            max_change = ChangeType.MAJOR
        elif new_cpu_tier < old_cpu_tier:
            _record_dimension("resources")
            max_change = _bump(ChangeType.MINOR)

        if new.resources.memory_mb > old.resources.memory_mb:
            _record_dimension("resources")
            breaking.append(
                f"memory increased: {old.resources.memory_mb}MB → {new.resources.memory_mb}MB"
            )
            max_change = ChangeType.MAJOR
        elif new.resources.memory_mb < old.resources.memory_mb:
            _record_dimension("resources")
            max_change = _bump(ChangeType.MINOR)

        added_sensors = set(new.resources.sensors) - set(old.resources.sensors)
        removed_sensors = set(old.resources.sensors) - set(new.resources.sensors)
        if added_sensors:
            _record_dimension("resources")
            breaking.extend(f"added sensor requirement: {s}" for s in sorted(added_sensors))
            max_change = ChangeType.MAJOR
        if removed_sensors:
            _record_dimension("resources")
            max_change = _bump(ChangeType.MINOR)

        if new.resources.network and not old.resources.network:
            _record_dimension("resources")
            breaking.append("network access required")
            max_change = ChangeType.MAJOR
        elif old.resources.network and not new.resources.network:
            _record_dimension("resources")
            max_change = _bump(ChangeType.MINOR)

        # --- 4. PermissionBoundary ---
        old_ops = set(old.permissions.allowed_ops)
        new_ops = set(new.permissions.allowed_ops)
        expanded_ops = new_ops - old_ops
        reduced_ops = old_ops - new_ops

        if expanded_ops:
            _record_dimension("permissions")
            breaking.extend(f"permission expansion: {op}" for op in sorted(expanded_ops))
            max_change = ChangeType.MAJOR
            logger.debug("contract_diff: permission expansion %s → MAJOR", expanded_ops)

        if reduced_ops:
            _record_dimension("permissions")
            max_change = _bump(ChangeType.MINOR)

        # --- 5. RecoverySemantics ---
        if old.recovery != new.recovery:
            _record_dimension("recovery")
            max_change = _bump(ChangeType.MINOR)
            logger.debug("contract_diff: recovery semantics changed → MINOR")

        # --- 6. VersionCompatibility ---
        if old.compatibility != new.compatibility:
            _record_dimension("compatibility")
            max_change = _bump(ChangeType.MINOR)

        logger.info(
            "contract_diff: %s → %s change_type=%s changed=%s",
            old.version,
            new.version,
            max_change.value,
            changes,
        )

        return ContractDiff(
            ecm_id=new.name,
            old_version=old.version,
            new_version=new.version,
            change_type=max_change,
            changed_dimensions=tuple(changes),
            breaking_changes=tuple(breaking),
            additions=tuple(additions),
            removals=tuple(removals),
        )

    def behavioral_diff(
        self,
        shadow_results: tuple[ShadowRunResult, ...],
    ) -> BehavioralDiffReport:
        """Analyse shadow_results and return an aggregated regression report.

        Compares old_output vs new_output for each run. Extra fields in
        new_output are not regressions. Missing fields, type mismatches, and
        value changes all count as regressions.
        """
        regressions: list[BehavioralRegression] = []

        for result in shadow_results:
            for key in result.old_output:
                old_val: Any = result.old_output[key]
                if key not in result.new_output:
                    regressions.append(
                        BehavioralRegression(
                            skill=result.skill,
                            run_id=result.run_id,
                            regression_type="missing_field",
                            field_path=key,
                            old_value=old_val,
                            new_value=None,
                        )
                    )
                    logger.debug(
                        "behavioral_diff: run=%s field=%s missing_field", result.run_id, key
                    )
                else:
                    new_val: Any = result.new_output[key]
                    # type comparison: use type() for strict check (not isinstance)
                    if type(old_val) is not type(new_val):
                        regressions.append(
                            BehavioralRegression(
                                skill=result.skill,
                                run_id=result.run_id,
                                regression_type="type_change",
                                field_path=key,
                                old_value=old_val,
                                new_value=new_val,
                            )
                        )
                        logger.debug(
                            "behavioral_diff: run=%s field=%s type_change %s→%s",
                            result.run_id,
                            key,
                            type(old_val).__name__,
                            type(new_val).__name__,
                        )
                    elif old_val != new_val:
                        regressions.append(
                            BehavioralRegression(
                                skill=result.skill,
                                run_id=result.run_id,
                                regression_type="value_change",
                                field_path=key,
                                old_value=old_val,
                                new_value=new_val,
                            )
                        )
                        logger.debug(
                            "behavioral_diff: run=%s field=%s value_change", result.run_id, key
                        )

        total = len(shadow_results)
        runs_with_regression = len({r.run_id for r in regressions})
        rate = runs_with_regression / total if total > 0 else 0.0

        if rate > _CRITICAL_THRESHOLD:
            status = BehavioralDiffStatus.CRITICAL
        elif rate > _DEGRADED_THRESHOLD:
            status = BehavioralDiffStatus.DEGRADED
        else:
            status = BehavioralDiffStatus.CLEAN

        logger.info(
            "behavioral_diff: total=%d regressions=%d rate=%.2f status=%s",
            total,
            runs_with_regression,
            rate,
            status.value,
        )

        return BehavioralDiffReport(
            total_runs=total,
            regression_count=runs_with_regression,
            regression_rate=rate,
            regressions=tuple(regressions),
            status=status,
        )
