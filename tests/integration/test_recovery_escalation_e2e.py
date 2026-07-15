"""End-to-end test for live 4-level recovery escalation + L4 hard block.

Drives the real bridge ASGI pipeline (``POST /api/intent`` →
``_run_intent_through_pipeline`` → ``RecoveryOrchestrator`` →
``RecoveryBridge.handle_failure_leveled``). The executor is forced to fail so
the *same* intent (stable ``intent_id``) re-submitted repeatedly climbs the
escalation ladder and, at L4, blocks execution until a validated human override.

Nothing here is xfail/skip; every assertion checks real runtime behaviour.
"""

from __future__ import annotations

import pytest
from bridge.app.aeros.executor_bridge import ExecutionResult
from bridge.app.main import app
from httpx import ASGITransport, AsyncClient


@pytest.fixture()
async def bridge_client():
    """Async client wired to the bridge ASGI app with lifespan run."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        async with app.router.lifespan_context(app):
            yield client


class _CountingFailExecutor:
    """Executor stand-in that always fails and counts how often it ran.

    A non-zero count proves the executor was actually invoked; a frozen count
    across a request proves the L4 hard block short-circuited before execution.
    """

    def __init__(self) -> None:
        self.calls = 0

    async def execute(self, effective_intent, execution_id):  # noqa: ANN001
        self.calls += 1
        return ExecutionResult(success=False, trace=[], skill_outputs={})


async def _allowed_intent_body() -> dict:
    """Return a governance-allowed StructuredIntent dict with a fixed intent_id."""
    intent, _ = await app.state.planner_adapter.parse("place the red cup into the tray")
    body = intent.model_dump()
    assert body["intent_id"], "intent_id must be populated for a stable recovery key"
    return body


@pytest.mark.asyncio
async def test_repeated_failure_climbs_l1_to_l4_then_hard_blocks(bridge_client) -> None:
    executor = _CountingFailExecutor()
    app.state.executor_bridge.execute = executor.execute  # type: ignore[method-assign]
    body = await _allowed_intent_body()

    # Four successive failures of the SAME intent climb the ladder.
    expected_levels = ["L1", "L2", "L3", "L4"]
    last_execution_id = None
    for i, expected in enumerate(expected_levels):
        resp = await bridge_client.post("/api/intent", json=body)
        assert resp.status_code == 200
        data = resp.json()
        # Verdict must actually reach execution for the test to be meaningful.
        assert data["decision"]["final_verdict"] in {"execute", "execute_modified"}
        result = data["execution_result"] or {}
        assert result["recovery_level"] == expected, (
            f"attempt {i}: expected {expected}, got {result.get('recovery_level')}"
        )
        # The executor ran on every one of these attempts (no premature block).
        assert executor.calls == i + 1
        record = app.state.execution_store[data["execution_id"]]
        # Fail-safe: a failed attempt is NEVER reported as a success.
        assert record["status"] != "done"
        last_execution_id = data["execution_id"]

    # Reaching L4 latched awaiting_override.
    assert app.state.execution_store[last_execution_id]["status"] == "awaiting_override"
    assert app.state.recovery_orchestrator.is_blocked(body["intent_id"])

    # Fifth attempt: HARD BLOCK — executor is NOT invoked again.
    resp = await bridge_client.post("/api/intent", json=body)
    blocked = resp.json()["execution_result"] or {}
    assert blocked["blocked"] is True
    assert blocked["success"] is False
    assert executor.calls == 4, "blocked attempt must not call the executor"

    # An `abort` override is accepted + audited but must NOT lift the block:
    # staying blocked on exhaustion is the fail-safe.
    abort_resp = await bridge_client.post(
        f"/api/execution/{last_execution_id}/override", json={"action": "abort"}
    )
    assert abort_resp.json()["accepted"] is True
    assert abort_resp.json()["block_cleared"] is False
    assert app.state.recovery_orchestrator.is_blocked(body["intent_id"])
    resp = await bridge_client.post("/api/intent", json=body)
    assert (resp.json()["execution_result"] or {})["blocked"] is True
    assert executor.calls == 4, "still blocked after abort"

    # Only a validated `approve` clears the L4 block.
    approve_resp = await bridge_client.post(
        f"/api/execution/{last_execution_id}/override", json={"action": "approve"}
    )
    assert approve_resp.json()["accepted"] is True
    assert approve_resp.json()["block_cleared"] is True
    assert not app.state.recovery_orchestrator.is_blocked(body["intent_id"])

    # After approval, execution resumes (executor runs again) and — because it
    # still fails — escalation restarts cleanly at L1.
    resp = await bridge_client.post("/api/intent", json=body)
    result = resp.json()["execution_result"] or {}
    assert executor.calls == 5, "approved intent must execute again"
    assert result["recovery_level"] == "L1"


@pytest.mark.asyncio
async def test_invalid_override_action_does_not_clear_block(bridge_client) -> None:
    executor = _CountingFailExecutor()
    app.state.executor_bridge.execute = executor.execute  # type: ignore[method-assign]
    body = await _allowed_intent_body()

    last_execution_id = None
    for _ in range(4):
        resp = await bridge_client.post("/api/intent", json=body)
        last_execution_id = resp.json()["execution_id"]
    assert app.state.recovery_orchestrator.is_blocked(body["intent_id"])

    # Unknown action is rejected by the bridge → block remains.
    resp = await bridge_client.post(
        f"/api/execution/{last_execution_id}/override", json={"action": "frobnicate"}
    )
    assert resp.json()["accepted"] is False
    assert resp.json()["block_cleared"] is False
    assert app.state.recovery_orchestrator.is_blocked(body["intent_id"])
