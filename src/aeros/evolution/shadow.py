"""Shadow mode execution engine.

Runs both the old and new ECM skill versions in parallel for a given skill
invocation, then aggregates results via the DiffEngine to detect regressions
before traffic is migrated.

The old version is the source of truth — its result is always returned.
The new version runs under a timeout and its errors never propagate.
"""

from __future__ import annotations

import asyncio
import datetime
import logging
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

from aeros.evolution.diff import DiffEngine
from aeros.evolution.types import (
    BehavioralDiffReport,
    ShadowRunResult,
    ShadowSessionResult,
)

logger = logging.getLogger(__name__)


class ShadowRunner:
    """Execute one paired (old + new) skill invocation in shadow mode.

    The old version controls; the new version observes with timeout protection.
    Only the old version's result is the source of truth.
    """

    def __init__(
        self,
        diff_engine: DiffEngine,
        audit_logger: Any = None,
        shadow_timeout_seconds: float = 10.0,
    ) -> None:
        """Configure the runner with its dependencies and execution timeout."""
        self._diff_engine = diff_engine
        self._audit_logger = audit_logger
        self._timeout = shadow_timeout_seconds

    async def run_once(
        self,
        old_skill_fn: Callable[..., Any],
        new_skill_fn: Callable[..., Awaitable[dict[str, Any]]],
        skill_name: str,
        args: dict[str, Any],
    ) -> ShadowRunResult:
        """Run skill_name with args against both versions and return the result pair.

        The old version is always awaited. The new version runs with a
        shadow_timeout_seconds deadline. Timeouts and exceptions in the new
        version are recorded as errors but never re-raised.
        """
        run_id = str(uuid.uuid4())
        timestamp = datetime.datetime.now(datetime.UTC).isoformat()

        # Start both tasks concurrently so old and new run in parallel.
        old_task: asyncio.Task[dict[str, Any]] = asyncio.create_task(old_skill_fn(**args))

        async def _safe_new() -> dict[str, Any]:
            """Run new skill with timeout and exception protection."""
            try:
                return await asyncio.wait_for(new_skill_fn(**args), timeout=self._timeout)
            except TimeoutError:
                logger.warning("shadow run_once: new skill timed out (run_id=%s)", run_id)
                return {"error": "timeout"}
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "shadow run_once: new skill raised %s (run_id=%s)",
                    type(exc).__name__,
                    run_id,
                )
                return {"error": str(exc)}

        new_task: asyncio.Task[dict[str, Any]] = asyncio.create_task(_safe_new())

        # Await old first (truth); its exceptions propagate normally.
        # new_task is already running concurrently.
        old_output: dict[str, Any] = await old_task
        new_output: dict[str, Any] = await new_task

        result = ShadowRunResult(
            run_id=run_id,
            skill=skill_name,
            old_output=old_output,
            new_output=new_output,
            timestamp=timestamp,
        )

        # Fire audit log if configured — never block on it.
        if self._audit_logger is not None:
            try:
                self._audit_logger(result)
            except Exception:  # noqa: BLE001
                logger.debug("shadow run_once: audit logger raised (ignored)")

        return result


class ShadowSession:
    """Orchestrate multiple ShadowRunner.run_once calls and aggregate results.

    Runs up to n_runs invocations and delegates behavioral analysis to
    DiffEngine. The session passes iff regression_rate < regression_threshold.
    """

    def __init__(
        self,
        runner: ShadowRunner,
        diff_engine: DiffEngine,
        n_runs: int = 10,
        regression_threshold: float = 0.1,
    ) -> None:
        """Configure session with runner, analyser, run count, and pass threshold."""
        self._runner = runner
        self._diff_engine = diff_engine
        self._n_runs = n_runs
        self._regression_threshold = regression_threshold

    async def execute(
        self,
        old_skill_fn: Callable[..., Any],
        new_skill_fn: Callable[..., Awaitable[dict[str, Any]]],
        skill_name: str,
        args_sequence: tuple[dict[str, Any], ...],
    ) -> ShadowSessionResult:
        """Execute n_runs shadow invocations and return a consolidated report.

        If args_sequence is shorter than n_runs it is cycled; if longer it is
        truncated. An empty args_sequence results in zero runs.
        passed is True iff regression_rate < regression_threshold.
        """
        results: list[ShadowRunResult] = []

        if args_sequence:
            for i in range(self._n_runs):
                args = args_sequence[i % len(args_sequence)]
                result = await self._runner.run_once(old_skill_fn, new_skill_fn, skill_name, args)
                results.append(result)

        behavioral_diff: BehavioralDiffReport = self._diff_engine.behavioral_diff(tuple(results))
        passed = behavioral_diff.regression_rate < self._regression_threshold

        summary = (
            f"runs={len(results)} regressions={behavioral_diff.regression_count} "
            f"rate={behavioral_diff.regression_rate:.3f} "
            f"status={behavioral_diff.status.value} passed={passed}"
        )
        logger.info("ShadowSession.execute: %s", summary)

        return ShadowSessionResult(
            ecm_id=skill_name,
            old_version="old",
            new_version="new",
            n_runs=len(results),
            behavioral_diff=behavioral_diff,
            passed=passed,
            summary=summary,
        )
