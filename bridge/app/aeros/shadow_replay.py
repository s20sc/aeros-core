"""Recorded-replay shadow execution.

Bridges the in-tree :class:`aeros.evolution.shadow.ShadowSession` to the
bridge's running ``execution_store`` so an upgrade can be vetted against the
recent intent traffic *without* invoking the real robot or loading two ECM
versions side-by-side. Per the AEROS design, the recorded outputs are the
source of truth, the new version is asked "would you have produced the
same verdict shape for the same intent?"; any divergence is a regression.

Today the bridge holds a single :class:`ContractView` per capability —
registering a version string is purely metadata. The "new-version verdict"
is therefore the same shape as the recorded one, so a clean replay yields
zero divergences. When the ECM loader gains version-aware contract loading
(an open question in the AEROS design), swapping in a real per-version verdict is a
one-line change in :func:`_recorded_verdict_shape` and the tests already
cover the divergence path via the optional ``new_verdict_fn`` seam.
"""

from __future__ import annotations

import contextlib
import logging
import threading
from collections.abc import Callable
from typing import Any

from aeros.evolution.diff import DiffEngine
from aeros.evolution.shadow import ShadowRunner, ShadowSession
from aeros.evolution.types import (
    BehavioralDiffReport,
    BehavioralDiffStatus,
    ShadowSessionResult,
)

logger = logging.getLogger(__name__)

# Design intent: any divergence from the recorded verdict shape fails the
# replay. The DiffEngine threshold uses strict <, so 0.0 still fails when
# regressions == 0 / total > 0; a tiny epsilon keeps "all clean" passing.
_REGRESSION_THRESHOLD = 1e-9


VerdictFn = Callable[[dict[str, Any]], dict[str, Any]]


def _recorded_verdict_shape(record: dict[str, Any]) -> dict[str, Any]:
    """Project an execution record into a comparison-stable verdict shape.

    Only fields that an ECM contract change could plausibly flip are kept —
    final verdict, modification count, success of any actual execution.
    Trace IDs and timestamps are deliberately excluded so identical decision
    paths over different runs compare equal.
    """
    decision = record.get("decision") or {}
    exec_result = record.get("execution_result") or {}
    return {
        "final_verdict": decision.get("final_verdict"),
        "modifications": len(decision.get("modifications") or []),
        "human_review": bool(decision.get("human_review")),
        "executed": bool(exec_result.get("success", False)) if exec_result else False,
    }


def _last_n_intent_records_for(
    execution_store: dict[str, Any],
    capability: str,
    n: int,
    lock: threading.Lock | None = None,
) -> list[dict[str, Any]]:
    """Return up to *n* most-recent intent records that exercised *capability*.

    Records are kept in insertion order in the dict; we iterate in reverse
    and pick the first *n* that look like real intent runs (skipping
    operator overrides, perturbation entries, and recovery scratchpads —
    see :func:`bridge.app.api.routes.get_execution_trace` for the kinds).

    When *lock* is supplied, the snapshot of dict values is taken
    under the lock so a concurrent writer cannot mutate the store
    mid-snapshot. The iteration over the local list afterwards is race-free.
    """
    matches: list[dict[str, Any]] = []
    cm = lock if lock is not None else contextlib.nullcontext()
    with cm:
        snapshot = list(execution_store.values())
    for record in reversed(snapshot):
        if not isinstance(record, dict):
            continue
        if record.get("kind") in {"operator_override", "perturbation", "recovery"}:
            continue
        intent = record.get("intent") or {}
        proposed = intent.get("proposed_skills") or []
        # The intent's proposed_skills carry the requested capability per
        # entry; match either at the intent level or via skills.
        capabilities = {entry.get("capability") for entry in proposed if isinstance(entry, dict)}
        if intent.get("requested_capability") == capability or capability in capabilities:
            matches.append(record)
        if len(matches) >= n:
            break
    return matches


class ShadowReplay:
    """Replay recent intents through a shadow comparison for an upgrade.

    The runner is intentionally thin: it adapts ``execution_store`` records
    into the args-sequence shape ``ShadowSession.execute`` expects, picks
    the recorded verdict as the old-version output, and asks
    ``new_verdict_fn`` for the new-version output. Tests inject a
    divergent ``new_verdict_fn`` to exercise the rejection path.
    """

    def __init__(
        self,
        execution_store: dict[str, Any],
        n_runs: int = 5,
        diff_engine: DiffEngine | None = None,
        execution_store_lock: threading.Lock | None = None,
    ) -> None:
        self._execution_store = execution_store
        self._n_runs = n_runs
        self._diff_engine = diff_engine or DiffEngine()
        self._runner = ShadowRunner(diff_engine=self._diff_engine)
        # snapshot the store under the same lock writers acquire so a
        # concurrent /api/intent finishing mid-replay cannot raise
        # "dictionary changed size during iteration".
        self._execution_store_lock = execution_store_lock

    async def run(
        self,
        *,
        capability: str,
        target_version: str,
        new_verdict_fn: VerdictFn | None = None,
    ) -> ShadowSessionResult:
        """Replay up to ``n_runs`` recent intents and return the session result.

        ``new_verdict_fn`` defaults to identity over the recorded verdict
        shape — production behaviour today, since the bridge keeps one
        ContractView per capability regardless of version (see module
        docstring for the upgrade path). Tests pass a divergent function to
        exercise the rejection branch.
        """
        new_fn = new_verdict_fn or _recorded_verdict_shape

        records = _last_n_intent_records_for(
            self._execution_store,
            capability,
            self._n_runs,
            lock=self._execution_store_lock,
        )

        if not records:
            empty_diff = BehavioralDiffReport(
                total_runs=0,
                regression_count=0,
                regression_rate=0.0,
                status=BehavioralDiffStatus.CLEAN,
            )
            summary = (
                f"shadow run: passed (0 replays, 0 divergences) — "
                f"no recent traffic for {capability}"
            )
            logger.info("ShadowReplay: %s", summary)
            return ShadowSessionResult(
                ecm_id=capability,
                old_version="recorded",
                new_version=target_version,
                n_runs=0,
                behavioral_diff=empty_diff,
                passed=True,
                summary=summary,
            )

        # Bind each record into the args shape ShadowSession.execute expects.
        # old_fn returns the recorded shape; new_fn returns the new-version
        # shape from new_verdict_fn (default = recorded shape, i.e. clean).
        async def _old_fn(*, record: dict[str, Any]) -> dict[str, Any]:
            return _recorded_verdict_shape(record)

        async def _new_fn(*, record: dict[str, Any]) -> dict[str, Any]:
            return new_fn(record)

        args_sequence: tuple[dict[str, Any], ...] = tuple(
            {"record": rec} for rec in records
        )

        session = ShadowSession(
            runner=self._runner,
            diff_engine=self._diff_engine,
            n_runs=len(records),
            regression_threshold=_REGRESSION_THRESHOLD,
        )
        result = await session.execute(_old_fn, _new_fn, capability, args_sequence)

        # Rephrase the summary in operator-facing terms (the canonical one
        # is internal-diagnostic). The investor demo prints this verbatim.
        divergences = result.behavioral_diff.regression_count
        verdict = "passed" if result.passed else "failed"
        summary = (
            f"shadow run: {verdict} ({result.n_runs} replays, "
            f"{divergences} divergence{'' if divergences == 1 else 's'})"
        )
        logger.info("ShadowReplay: %s", summary)

        # ShadowSessionResult is frozen; return a copy with the bridge-style
        # version labels and the operator summary.
        return ShadowSessionResult(
            ecm_id=result.ecm_id,
            old_version="recorded",
            new_version=target_version,
            n_runs=result.n_runs,
            behavioral_diff=result.behavioral_diff,
            passed=result.passed,
            summary=summary,
        )
