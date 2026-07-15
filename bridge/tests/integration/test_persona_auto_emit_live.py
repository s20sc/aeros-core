"""Live integration tests for the persona auto-emit hooks.

Exercise the *running bridge*: requests go through FastAPI, hit the
real PolicyEngine + ExecutorBridge, and the persona_adaptation rows are
read back from the same PersistentAgent the bridge writes into. The
unit tests under ``tests/runtime/test_persona_emit.py`` cover the
emitter API in isolation; this file is the load-bearing acceptance bar
that the wiring is real (not just a constructor smoke).

Regression contract: a wiring shape that constructs ``PersonaAdaptation
Emitter`` outside ``bridge/app/main.py`` lifespan (e.g., only inside the
standalone ``RuntimeGateway``) leaves the live FastAPI ``/api/intent``
→ ``ExecutorBridge`` path with no emitter, so real skill failures never
auto-emit ``skill_confidence_decrease`` rows. These tests fail in that
shape and pass once lifespan owns construction.
"""

from __future__ import annotations

from typing import Any

import pytest

from aeros.audit.signer import verify_event
from aeros.runtime.persona_emit import PERSONA_ADAPTATION_KIND
from aeros.runtime.persona_event import PersonaAdaptiveEvent
from bridge.tests._helpers import make_intent


def _persona_adaptation_rows(state: Any) -> list[Any]:
    """All persona_adaptation rows on the live bridge's persistent agent."""
    agent = state.persistent_agent
    return list(agent.episodic.by_kind(PERSONA_ADAPTATION_KIND))


def _row_to_event(payload: dict[str, Any]) -> PersonaAdaptiveEvent:
    event_dict = payload["event"]
    assert isinstance(event_dict, dict)
    return PersonaAdaptiveEvent(**event_dict)


def _verify_row(payload: dict[str, Any]) -> bool:
    event = _row_to_event(payload)
    return verify_event(
        event,
        signature_hex=str(payload["signature"]),
        signer_pubkey_hex=str(payload["signer_pubkey"]),
    )


@pytest.mark.integration
@pytest.mark.asyncio
async def test_bridge_lifespan_wires_persona_emitter(client) -> None:
    """``app.state.persona_emitter`` is populated; ExecutorBridge sees it.

    Failure mode this catches: a future refactor pulls the emitter out
    of bridge lifespan again and breaks every other test in this file
    silently. Asserting the wiring directly keeps the diagnostic
    visible.
    """
    state = client._transport.app.state  # type: ignore[attr-defined]
    assert state.persona_emitter is not None
    # ExecutorBridge holds the same instance, not a copy.
    assert state.executor_bridge._persona_emitter is state.persona_emitter  # noqa: SLF001


@pytest.mark.integration
@pytest.mark.asyncio
async def test_emergency_stop_override_emits_signed_drift_event(client) -> None:
    """POST /api/override with action=emergency_stop writes a signed
    persona_adaptation drift_event row into episodic memory."""
    state = client._transport.app.state  # type: ignore[attr-defined]
    before = _persona_adaptation_rows(state)

    resp = await client.post(
        "/api/override",
        json={
            "action": "emergency_stop",
            "actor": "human_operator",
            "reason": "live integration test",
        },
    )
    assert resp.status_code == 200
    assert resp.json()["accepted"] is True

    after = _persona_adaptation_rows(state)
    new_rows = after[len(before):]
    assert len(new_rows) >= 1, (
        "expected at least one new persona_adaptation row after emergency_stop"
    )
    drift_rows = [
        r for r in new_rows if _row_to_event(r.payload).kind == "drift_event"
    ]
    assert drift_rows, "no drift_event row found after emergency_stop"
    payload = drift_rows[-1].payload
    assert _verify_row(payload), (
        "drift_event row written but signature does not verify"
    )
    event = _row_to_event(payload)
    assert event.delta == {"severity": "high", "reason": "emergency_stop"}


@pytest.mark.integration
@pytest.mark.asyncio
async def test_failed_skill_threshold_emits_signed_skill_confidence_decrease(
    client,
) -> None:
    """N consecutive ECM exceptions through /api/intent emit one
    skill_confidence_decrease persona_adaptation row with a valid signature.
    """
    state = client._transport.app.state  # type: ignore[attr-defined]
    before = _persona_adaptation_rows(state)

    capability = "manipulation.grasp"

    # Swap the live ECM for one that always raises so we can drive the
    # failure-threshold path without touching the planner. The original
    # ECM is restored at the end of the test.
    original = state.executor_bridge._registry[capability]  # noqa: SLF001

    class _AlwaysFailECM:
        async def execute(self, *, skill: Any, world_state: Any) -> Any:
            raise RuntimeError("test-injected ECM failure")

    state.executor_bridge._registry[capability] = _AlwaysFailECM()  # noqa: SLF001
    threshold = state.persona_emitter.failure_threshold

    try:
        for i in range(threshold):
            # The intent carries only the capability under test so the
            # injected failure is the first (and only) skill outcome the
            # emitter counts.
            intent = make_intent(
                [capability],
                goal=f"trigger {capability} failure {i + 1}",
                risk_level="medium",
                extra_context={"object": "red_cup", "target": "tray"},
                planner_id="auto-emit-live-test",
            )
            resp = await client.post(
                "/api/intent", json=intent.model_dump(mode="json")
            )
            assert resp.status_code == 200
            assert resp.json()["decision"]["final_verdict"] in {
                "execute",
                "execute_modified",
            }, (
                "intent rejected before reaching ExecutorBridge: "
                f"{resp.json()['decision']['final_verdict']}"
            )
    finally:
        state.executor_bridge._registry[capability] = original  # noqa: SLF001

    after = _persona_adaptation_rows(state)
    new_rows = after[len(before):]
    skill_rows = [
        r
        for r in new_rows
        if _row_to_event(r.payload).kind == "skill_confidence_decrease"
    ]
    assert skill_rows, (
        f"expected a skill_confidence_decrease row after {threshold} "
        f"failures, got {len(new_rows)} new rows"
    )
    payload = skill_rows[-1].payload
    event = _row_to_event(payload)
    assert event.capability == capability
    assert _verify_row(payload), (
        "skill_confidence_decrease row written but signature does not verify"
    )


@pytest.mark.integration
@pytest.mark.asyncio
async def test_skill_success_after_failures_resets_counter(client) -> None:
    """A successful skill between failures resets the consecutive counter so
    the next failure starts from zero (i.e. doesn't immediately emit)."""
    state = client._transport.app.state  # type: ignore[attr-defined]
    emitter = state.persona_emitter
    capability = "manipulation.grasp"
    threshold = emitter.failure_threshold

    original = state.executor_bridge._registry[capability]  # noqa: SLF001

    class _AlwaysFailECM:
        async def execute(self, *, skill: Any, world_state: Any) -> Any:
            raise RuntimeError("test-injected ECM failure")

    try:
        # threshold-1 failures, then a success.
        state.executor_bridge._registry[capability] = _AlwaysFailECM()  # noqa: SLF001
        for _ in range(threshold - 1):
            intent = make_intent(
                [capability],
                goal="failure burst",
                risk_level="medium",
                extra_context={"object": "red_cup", "target": "tray"},
                planner_id="auto-emit-live-test",
            )
            await client.post("/api/intent", json=intent.model_dump(mode="json"))

        # Restore the real ECM and run a successful intent.
        state.executor_bridge._registry[capability] = original  # noqa: SLF001
        intent = make_intent(
            [capability],
            goal="successful intent",
            risk_level="medium",
            extra_context={"object": "red_cup", "target": "tray"},
            planner_id="auto-emit-live-test",
        )
        resp = await client.post(
            "/api/intent", json=intent.model_dump(mode="json")
        )
        assert resp.status_code == 200

        assert emitter.consecutive_failures(capability) == 0
    finally:
        state.executor_bridge._registry[capability] = original  # noqa: SLF001
