"""Gated deployment pipeline for ECM contract upgrades.

A GatedPipeline sequences multiple PipelineStage objects, each of which must
pass before the next is entered. Supports pause / resume / cancel controls
for human-in-the-loop approval gates.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from abc import ABC, abstractmethod
from datetime import UTC, datetime
from typing import Any

from aeros.evolution.types import (
    DeploymentContext,
    DeploymentResult,
    DeploymentStageResult,
    DeploymentStatus,
    FailureMode,
    PipelineConfig,
    PolicyImpact,
    StageStatus,
    emit_audit,
)


def _now() -> str:
    """Return current UTC timestamp as ISO string."""
    return datetime.now(UTC).isoformat()


class PipelineStage(ABC):
    """Abstract base for a single gated pipeline stage.

    Subclasses declare a *name* and a *on_failure* policy, then implement
    ``execute`` to perform the stage's work and return a result record.
    """

    name: str = ""
    on_failure: FailureMode = FailureMode.BLOCK

    @abstractmethod
    async def execute(self, ctx: DeploymentContext) -> DeploymentStageResult:
        """Run this stage within *ctx* and return a result record.

        Must not raise; errors should be captured in the returned
        ``DeploymentStageResult`` with ``status=StageStatus.FAILED``.
        """


# ---------------------------------------------------------------------------
# Built-in Stage implementations
# ---------------------------------------------------------------------------


class Stage1ContractCheck(PipelineStage):
    """Check contract compatibility between old and new ECM versions."""

    name: str = "contract_check"
    on_failure: FailureMode = FailureMode.BLOCK

    def __init__(self, contract_checker: Any) -> None:
        """Wire up contract checker dependency."""
        self._checker = contract_checker

    async def execute(self, ctx: DeploymentContext) -> DeploymentStageResult:
        """Call upgrade_check and fail if incompatible issues are found."""
        started = _now()
        try:
            result = self._checker.upgrade_check(ctx.old_contract, ctx.new_contract)
            passed = result.compatible
            details = "; ".join(str(i) for i in result.issues) if not passed else "compatible"
            status = StageStatus.PASSED if passed else StageStatus.FAILED
        except Exception as exc:
            details = f"contract check error: {exc}"
            status = StageStatus.FAILED
        return DeploymentStageResult(
            stage=self.name,
            status=status,
            started_at=started,
            completed_at=_now(),
            details=details,
        )


class Stage2PolicyCheck(PipelineStage):
    """Verify that new permissions required by the upgrade are policy-allowed.

    When a governance *policy_evaluator* is supplied, each skill listed in the
    new contract is evaluated via ``evaluator.evaluate(skill, EvalContext())``.
    A DENY decision from any skill causes the stage to fail.  If no evaluator
    is provided, the stage falls back to the simple blocked-permission list.
    """

    name: str = "policy_check"
    on_failure: FailureMode = FailureMode.BLOCK

    def __init__(
        self,
        blocked_permissions: set[str] | None = None,
        policy_evaluator: Any = None,
    ) -> None:
        """Wire up optional policy evaluator and blocked-permission fallback list."""
        self._blocked: set[str] = blocked_permissions or set()
        self._evaluator = policy_evaluator

    async def execute(self, ctx: DeploymentContext) -> DeploymentStageResult:
        """Check PolicyImpact from the new contract for blocked permissions.

        If a PolicyEvaluator is configured, calls it for each skill in the new
        contract.  Falls back to the blocked-permission list when no evaluator
        is present.
        """
        started = _now()

        # --- policy evaluator path ---
        if self._evaluator is not None and ctx.new_contract is not None:
            from aeros.governance.types import EvalContext, PolicyAction  # noqa: PLC0415

            skills: list[str] = []
            if hasattr(ctx.new_contract, "functional") and hasattr(
                ctx.new_contract.functional, "skills"
            ):
                skills = list(ctx.new_contract.functional.skills)

            for skill in skills:
                try:
                    decision = await self._evaluator.evaluate(skill, EvalContext())
                    if decision.action == PolicyAction.DENY:
                        return DeploymentStageResult(
                            stage=self.name,
                            status=StageStatus.FAILED,
                            started_at=started,
                            completed_at=_now(),
                            details=f"policy denied skill: {skill}",
                            issues=(f"denied: {skill}",),
                        )
                except Exception as exc:  # noqa: BLE001
                    return DeploymentStageResult(
                        stage=self.name,
                        status=StageStatus.FAILED,
                        started_at=started,
                        completed_at=_now(),
                        details=f"policy evaluator error for skill {skill}: {exc}",
                    )
            return DeploymentStageResult(
                stage=self.name,
                status=StageStatus.PASSED,
                started_at=started,
                completed_at=_now(),
                details="all skills allowed by policy evaluator",
            )

        # --- Fallback: blocked-permission list ---
        policy_impact: PolicyImpact | None = None
        if hasattr(ctx.new_contract, "policy_impact"):
            policy_impact = ctx.new_contract.policy_impact

        blocked_found: list[str] = []
        if policy_impact is not None:
            for perm in policy_impact.new_permissions_required:
                if perm in self._blocked:
                    blocked_found.append(perm)

        if blocked_found:
            details = f"blocked permissions: {', '.join(blocked_found)}"
            status = StageStatus.FAILED
        else:
            details = "all permissions allowed"
            status = StageStatus.PASSED

        return DeploymentStageResult(
            stage=self.name,
            status=status,
            started_at=started,
            completed_at=_now(),
            details=details,
        )


class Stage3ShadowMode(PipelineStage):
    """Run shadow mode session to detect behavioral regressions.

    Requires *old_skill_fn* and *new_skill_fn* callables that match the
    ShadowSession.execute() signature.  *skill_samples* in the
    DeploymentContext provides the args_sequence fed to each run.
    """

    name: str = "shadow_mode"
    on_failure: FailureMode = FailureMode.BLOCK

    def __init__(
        self,
        shadow_session: Any,
        old_skill_fn: Any,
        new_skill_fn: Any,
        skill_name: str = "default",
        config: PipelineConfig | None = None,
    ) -> None:
        """Wire up shadow session, skill callables, and pipeline config."""
        self._session = shadow_session
        self._old_skill_fn = old_skill_fn
        self._new_skill_fn = new_skill_fn
        self._skill_name = skill_name
        self._config = config or PipelineConfig()

    async def execute(self, ctx: DeploymentContext) -> DeploymentStageResult:
        """Skip if config.skip_shadow is True; otherwise run shadow session.

        Calls ShadowSession.execute(old_skill_fn, new_skill_fn, skill_name,
        args_sequence) where args_sequence comes from ctx.skill_samples.
        """
        started = _now()
        if self._config.skip_shadow:
            return DeploymentStageResult(
                stage=self.name,
                status=StageStatus.SKIPPED,
                started_at=started,
                completed_at=_now(),
                details="skipped via config",
            )
        try:
            result = await self._session.execute(
                self._old_skill_fn,
                self._new_skill_fn,
                self._skill_name,
                tuple(ctx.skill_samples),
            )
            status = StageStatus.PASSED if result.passed else StageStatus.FAILED
            details = result.summary
        except Exception as exc:
            status = StageStatus.FAILED
            details = f"shadow session error: {exc}"
        return DeploymentStageResult(
            stage=self.name,
            status=status,
            started_at=started,
            completed_at=_now(),
            details=details,
        )


class Stage4CanaryDeploy(PipelineStage):
    """Mark deployment as canary phase; skip if configured."""

    name: str = "canary_deploy"
    on_failure: FailureMode = FailureMode.WARN

    def __init__(self, config: PipelineConfig | None = None) -> None:
        """Accept pipeline config to check skip_canary flag."""
        self._config = config or PipelineConfig()

    async def execute(self, ctx: DeploymentContext) -> DeploymentStageResult:
        """Record canary metadata; real traffic splitting handled externally."""
        started = _now()
        if self._config.skip_canary:
            return DeploymentStageResult(
                stage=self.name,
                status=StageStatus.SKIPPED,
                started_at=started,
                completed_at=_now(),
                details="skipped via config",
            )
        details = (
            f"canary at {self._config.canary_percentage * 100:.1f}% "
            f"for {self._config.canary_duration_minutes}min"
        )
        return DeploymentStageResult(
            stage=self.name,
            status=StageStatus.PASSED,
            started_at=started,
            completed_at=_now(),
            details=details,
        )


class Stage5FullActivation(PipelineStage):
    """Activate the new version in the registry as PUBLISHED."""

    name: str = "full_activation"
    on_failure: FailureMode = FailureMode.BLOCK

    def __init__(self, registry: Any) -> None:
        """Wire up version registry."""
        self._registry = registry

    async def execute(self, ctx: DeploymentContext) -> DeploymentStageResult:
        """Call registry.update_status to publish the new version."""
        from aeros.evolution.types import VersionStatus

        started = _now()
        try:
            await self._registry.update_status(ctx.ecm_id, ctx.new_version, VersionStatus.PUBLISHED)
            status = StageStatus.PASSED
            details = f"activated {ctx.new_version}"
        except Exception as exc:
            status = StageStatus.FAILED
            details = f"activation error: {exc}"
        return DeploymentStageResult(
            stage=self.name,
            status=status,
            started_at=started,
            completed_at=_now(),
            details=details,
        )


class Stage6OldVersionRetention(PipelineStage):
    """Record the retention deadline for the previous version."""

    name: str = "old_version_retention"
    on_failure: FailureMode = FailureMode.WARN

    def __init__(self, config: PipelineConfig | None = None) -> None:
        """Accept pipeline config for retention days setting."""
        self._config = config or PipelineConfig()

    async def execute(self, ctx: DeploymentContext) -> DeploymentStageResult:
        """Log old version retention period; no active deletion performed here."""
        started = _now()
        days = self._config.old_version_retention_days
        details = f"old version {ctx.old_version!r} retained for {days} day(s) before archival"
        return DeploymentStageResult(
            stage=self.name,
            status=StageStatus.PASSED,
            started_at=started,
            completed_at=_now(),
            details=details,
        )


# ---------------------------------------------------------------------------
# GatedPipeline orchestrator
# ---------------------------------------------------------------------------


class GatedPipeline:
    """Orchestrate a multi-stage gated deployment for an ECM version upgrade.

    Stages are executed in declaration order. A BLOCK-mode failure halts the
    pipeline; a WARN-mode failure records the issue and continues.
    """

    def __init__(
        self,
        stages: list[PipelineStage] | None = None,
        registry: Any = None,
        audit_logger: Any = None,
        config: PipelineConfig | None = None,
    ) -> None:
        """Wire up all stage dependencies and pipeline configuration."""
        self._config = config or PipelineConfig()
        self._stages: list[PipelineStage] = stages or []
        self._registry = registry
        self._audit = audit_logger
        # Maps deployment_id -> current control status
        self._deployments: dict[str, DeploymentStatus] = {}

    async def deploy(
        self,
        ecm_id: str,
        new_version: str,
        old_version: str = "",
        ctx: DeploymentContext | None = None,
    ) -> DeploymentResult:
        """Execute all stages in order. Stop on BLOCK failure.

        Returns a DeploymentResult regardless of outcome — never raises.
        """
        deployment_id = str(uuid.uuid4())
        self._deployments[deployment_id] = DeploymentStatus.IN_PROGRESS
        stage_results: list[DeploymentStageResult] = []
        t_start = time.monotonic()

        # Build context if not provided
        effective_ctx = ctx or DeploymentContext(
            deployment_id=deployment_id,
            ecm_id=ecm_id,
            old_version=old_version,
            new_version=new_version,
            started_at=_now(),
        )

        for stage in self._stages:
            # Check for cancellation
            if self._deployments.get(deployment_id) == DeploymentStatus.CANCELLED:
                break

            # Wait while paused
            while self._deployments.get(deployment_id) == DeploymentStatus.PAUSED:
                await asyncio.sleep(0.05)

            # Re-check cancellation after resume
            if self._deployments.get(deployment_id) == DeploymentStatus.CANCELLED:
                break

            result = await stage.execute(effective_ctx)
            stage_results.append(result)

            # Log each stage if audit is available
            if self._audit is not None:
                await emit_audit(
                    self._audit,
                    event_type="stage_completed",
                    source=deployment_id,
                    action=stage.name,
                    decision=result.status.value,
                    context={
                        "deployment_id": deployment_id,
                        "stage": stage.name,
                        "status": result.status.value,
                    },
                )

            # BLOCK failure halts pipeline
            if result.status == StageStatus.FAILED and stage.on_failure == FailureMode.BLOCK:
                duration = time.monotonic() - t_start
                self._deployments[deployment_id] = DeploymentStatus.FAILED
                return DeploymentResult(
                    deployment_id=deployment_id,
                    ecm_id=ecm_id,
                    old_version=old_version,
                    new_version=new_version,
                    final_status=DeploymentStatus.FAILED,
                    stage_results=tuple(stage_results),
                    duration=duration,
                )

        # Determine final status
        was_cancelled = self._deployments.get(deployment_id) == DeploymentStatus.CANCELLED
        final_status = DeploymentStatus.CANCELLED if was_cancelled else DeploymentStatus.COMPLETED
        duration = time.monotonic() - t_start
        self._deployments[deployment_id] = final_status

        return DeploymentResult(
            deployment_id=deployment_id,
            ecm_id=ecm_id,
            old_version=old_version,
            new_version=new_version,
            final_status=final_status,
            stage_results=tuple(stage_results),
            duration=duration,
        )

    async def pause(self, deployment_id: str) -> None:
        """Pause an in-progress deployment at the next stage boundary."""
        self._deployments[deployment_id] = DeploymentStatus.PAUSED

    async def resume(self, deployment_id: str) -> None:
        """Resume a previously paused deployment from the stage it stopped at."""
        self._deployments[deployment_id] = DeploymentStatus.IN_PROGRESS

    async def cancel(self, deployment_id: str) -> None:
        """Cancel an in-progress or paused deployment."""
        self._deployments[deployment_id] = DeploymentStatus.CANCELLED
