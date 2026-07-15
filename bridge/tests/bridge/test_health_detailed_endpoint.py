"""Tests for GET /api/health/detailed endpoint and version field.

``/health/detailed`` is unauthenticated (health probes
conventionally are), so it must expose only aggregate, name-free counters.
It must NOT leak per-record episodic summaries, intent ids, actor names,
skill / capability names, versions, or free-text failure reasons. These
tests pin that contract down and guard the probe cost bound.
"""
from __future__ import annotations

import json
import threading
from unittest.mock import MagicMock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from bridge.app.api.routes import router

# Sensitive substrings seeded into the mock state below. None of these may
# appear anywhere in the unauthenticated /health/detailed response body.
_SENSITIVE_CAPABILITY = "perception.locate_object"
_SENSITIVE_SUMMARY = "grasp failure → L1 retry, success=True"
_SENSITIVE_INTENT_ID = "intent-001"
_SENSITIVE_REASON = "shadow run passed for operator alice"
_SENSITIVE_ACTOR = "alice"


def _build_test_app() -> FastAPI:
    """Build a minimal FastAPI app with enough state for /health/detailed."""
    app = FastAPI()
    app.include_router(router, prefix="/api")
    app.state.execution_store = {}
    app.state.execution_store_lock = threading.Lock()
    app.state.execution_store_max = 100
    app.state.active_ecm_versions = {
        "perception.locate_object": "1.1.0",
        "manipulation.grasp": "1.0.0",
        "manipulation.place": "1.1.0",
        "navigation.move_to": "1.1.0",
    }
    app.state.known_ecm_versions = {
        "perception.locate_object": ["1.0.0", "1.1.0"],
        "manipulation.grasp": ["1.0.0"],
        "manipulation.place": ["1.0.0", "1.1.0"],
        "navigation.move_to": ["1.0.0", "1.1.0"],
    }
    app.state.robot_backend = "MockRobot"
    app.state.evolution_audit = []
    app.state.semantic_consolidator = None
    app.state.registered_capabilities = list(app.state.active_ecm_versions.keys())

    # Minimal PersistentAgent mock with episodic records
    agent = MagicMock()
    agent.identity_hash = "abc123" * 10
    agent.identity_drift.return_value = 0.0

    # Mock episodic records — seeded with sensitive free text / ids.
    mock_records = [
        MagicMock(
            timestamp="2026-01-01T00:00:00Z",
            kind="intent",
            summary="verdict=execute",
            intent_id=_SENSITIVE_INTENT_ID,
            payload={"verdict": "execute"},
        ),
        MagicMock(
            timestamp="2026-01-01T00:01:00Z",
            kind="operator_override",
            summary=f"emergency_stop by {_SENSITIVE_ACTOR}",
            intent_id=None,
            payload={},
        ),
        MagicMock(
            timestamp="2026-01-01T00:02:00Z",
            kind="recovery",
            summary=_SENSITIVE_SUMMARY,
            intent_id=None,
            payload={},
        ),
    ]
    agent.episodic.recent.return_value = mock_records
    app.state.persistent_agent = agent

    return app


# ---------- /api/health version field ---------- #


def test_health_returns_version():
    """GET /api/health must include a 'version' field."""
    app = _build_test_app()
    client = TestClient(app)
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert "version" in body
    assert isinstance(body["version"], str)
    assert len(body["version"]) > 0


# ---------- /api/health/detailed basic shape ---------- #


def test_health_detailed_returns_200():
    app = _build_test_app()
    client = TestClient(app)
    resp = client.get("/api/health/detailed")
    assert resp.status_code == 200


def test_health_detailed_has_status():
    app = _build_test_app()
    client = TestClient(app)
    body = client.get("/api/health/detailed").json()
    assert body["status"] == "healthy"


def test_health_detailed_has_version():
    app = _build_test_app()
    client = TestClient(app)
    body = client.get("/api/health/detailed").json()
    assert "version" in body
    assert isinstance(body["version"], str)


def test_health_detailed_has_uptime():
    app = _build_test_app()
    client = TestClient(app)
    body = client.get("/api/health/detailed").json()
    assert "uptime_seconds" in body
    assert isinstance(body["uptime_seconds"], (int, float))
    assert body["uptime_seconds"] >= 0


def test_health_detailed_has_identity():
    app = _build_test_app()
    client = TestClient(app)
    body = client.get("/api/health/detailed").json()
    assert body["identity_hash"] == ("abc123" * 10)[:16]
    assert body["identity_drift"] == 0.0


def test_health_detailed_has_robot_backend():
    app = _build_test_app()
    client = TestClient(app)
    body = client.get("/api/health/detailed").json()
    assert body["robot_backend"] == "MockRobot"


# ---------- core contract: NO sensitive fields leak ---------- #


def test_health_detailed_does_not_leak_sensitive_strings():
    """The whole serialized body must not contain any seeded sensitive value."""
    app = _build_test_app()
    app.state.evolution_audit = [
        {
            "timestamp": "2026-01-01T00:00:00Z",
            "action": "upgrade",
            "capability": _SENSITIVE_CAPABILITY,
            "from_version": "1.0.0",
            "to_version": "1.1.0",
            "reason": _SENSITIVE_REASON,
        },
    ]
    client = TestClient(app)
    raw = client.get("/api/health/detailed").text

    for needle in (
        _SENSITIVE_CAPABILITY,
        _SENSITIVE_SUMMARY,
        _SENSITIVE_INTENT_ID,
        _SENSITIVE_REASON,
        _SENSITIVE_ACTOR,
        "manipulation.grasp",
        "navigation.move_to",
    ):
        assert needle not in raw, f"sensitive value leaked: {needle!r}"


def test_health_detailed_has_no_recent_audit_section():
    """The per-record audit section (summary/intent_id) must be gone."""
    app = _build_test_app()
    client = TestClient(app)
    body = client.get("/api/health/detailed").json()
    assert "recent_audit" not in body

    # And no nested object anywhere carries summary / intent_id keys.
    def _walk(obj):
        if isinstance(obj, dict):
            assert "summary" not in obj
            assert "intent_id" not in obj
            for v in obj.values():
                _walk(v)
        elif isinstance(obj, list):
            for v in obj:
                _walk(v)

    _walk(body)


# ---------- ecm_status section: aggregate counts, no names ---------- #


def test_health_detailed_ecm_status_is_aggregate_only():
    app = _build_test_app()
    client = TestClient(app)
    body = client.get("/api/health/detailed").json()
    ecm_status = body["ecm_status"]
    assert isinstance(ecm_status, dict)
    assert ecm_status["active_count"] == 4
    execs = ecm_status["executions"]
    for key in ("total", "succeeded", "failed", "pending_review"):
        assert key in execs
        assert isinstance(execs[key], int)
    # No capability / version keys anywhere in this section.
    assert "capability" not in json.dumps(ecm_status)
    assert "active_version" not in json.dumps(ecm_status)


# ---------- memory_trends section: counts + bounded kind vocabulary ---------- #


def test_health_detailed_has_memory_trends():
    app = _build_test_app()
    client = TestClient(app)
    body = client.get("/api/health/detailed").json()
    mt = body["memory_trends"]
    assert isinstance(mt, dict)
    assert "episodic_count" in mt
    assert "by_kind" in mt
    assert "semantic_facts_count" in mt


def test_health_detailed_memory_trends_episodic_count():
    app = _build_test_app()
    client = TestClient(app)
    body = client.get("/api/health/detailed").json()
    assert body["memory_trends"]["episodic_count"] == 3  # mock has 3 records


def test_health_detailed_memory_trends_by_kind():
    app = _build_test_app()
    client = TestClient(app)
    body = client.get("/api/health/detailed").json()
    by_kind = body["memory_trends"]["by_kind"]
    assert by_kind.get("intent") == 1
    assert by_kind.get("operator_override") == 1
    assert by_kind.get("recovery") == 1


def test_health_detailed_by_kind_buckets_capability_shaped_kind():
    """Regression: an episodic record whose ``kind`` is a
    capability/skill-shaped string must NOT be reflected verbatim in
    ``by_kind``; it must be bucketed into ``other`` (count preserved)."""
    app = _build_test_app()
    capability_kind = "perception.locate_object"
    # Inject a record whose kind is a capability name, alongside the existing
    # bounded-vocabulary records seeded by _build_test_app.
    injected = MagicMock(
        timestamp="2026-01-01T00:03:00Z",
        kind=capability_kind,
        summary="kind-injection probe",
        intent_id=None,
        payload={},
    )
    base_records = list(app.state.persistent_agent.episodic.recent.return_value)
    app.state.persistent_agent.episodic.recent.return_value = base_records + [injected]

    raw = TestClient(app).get("/api/health/detailed").text
    body = json.loads(raw)
    by_kind = body["memory_trends"]["by_kind"]

    # The raw capability string never appears anywhere in the response body.
    assert capability_kind not in raw
    # The injected record is counted, but only under the "other" bucket.
    assert capability_kind not in by_kind
    assert by_kind.get("other") == 1
    # Bounded-vocabulary kinds still pass through untouched.
    assert by_kind.get("intent") == 1
    assert by_kind.get("recovery") == 1


# ---------- evolution_audit section: counts by action, no names ---------- #


def test_health_detailed_evolution_audit_is_aggregate():
    app = _build_test_app()
    client = TestClient(app)
    body = client.get("/api/health/detailed").json()
    ev = body["evolution_audit"]
    assert isinstance(ev, dict)
    assert ev["total"] == 0
    assert ev["by_action"] == {}


def test_health_detailed_evolution_audit_counts_actions():
    app = _build_test_app()
    app.state.evolution_audit = [
        {
            "timestamp": "2026-01-01T00:00:00Z",
            "action": "upgrade",
            "capability": _SENSITIVE_CAPABILITY,
            "from_version": "1.0.0",
            "to_version": "1.1.0",
            "reason": _SENSITIVE_REASON,
        },
        {
            "timestamp": "2026-01-01T00:05:00Z",
            "action": "upgrade",
            "capability": "manipulation.grasp",
            "from_version": "1.0.0",
            "to_version": "1.1.0",
            "reason": "another reason",
        },
        {
            "timestamp": "2026-01-01T00:10:00Z",
            "action": "rollback",
            "capability": "navigation.move_to",
            "from_version": "1.1.0",
            "to_version": "1.0.0",
            "reason": "regression",
        },
    ]
    client = TestClient(app)
    body = client.get("/api/health/detailed").json()
    ev = body["evolution_audit"]
    assert ev["total"] == 3
    assert ev["by_action"] == {"upgrade": 2, "rollback": 1}


def test_health_detailed_by_action_buckets_freetext_action():
    """Regression: an evolution_audit entry whose ``action`` is
    free text (e.g. a failure reason mis-stored as the action) must NOT be
    reflected verbatim in ``by_action``; it is bucketed into ``other`` with
    the count preserved. Allowlisted actions still pass through."""
    app = _build_test_app()
    freetext_action = "SENSITIVE_REASON_ZZ install failed open with token"
    app.state.evolution_audit = [
        {
            "timestamp": "2026-01-01T00:00:00Z",
            "action": freetext_action,
            "capability": _SENSITIVE_CAPABILITY,
            "from_version": "1.0.0",
            "to_version": "1.1.0",
            "reason": _SENSITIVE_REASON,
        },
        {
            "timestamp": "2026-01-01T00:05:00Z",
            "action": "upgrade",
            "capability": "manipulation.grasp",
            "from_version": "1.0.0",
            "to_version": "1.1.0",
            "reason": "ok",
        },
    ]
    raw = TestClient(app).get("/api/health/detailed").text
    body = json.loads(raw)
    by_action = body["evolution_audit"]["by_action"]

    assert freetext_action not in raw
    assert freetext_action not in by_action
    assert by_action.get("other") == 1
    assert by_action.get("upgrade") == 1


# ---------- fuzz: ANY field carrying a sentinel must never leak ---------- #


def test_health_detailed_fuzz_sentinel_never_leaks_from_any_field():
    """Inject the SAME sensitive sentinel into every free-text / name-shaped
    field of both an episodic record and an evolution_audit entry, then assert
    the sentinel appears nowhere in the whole /health/detailed response.

    This closes the *class* of leak (any string field reflected as an
    aggregation key or echoed verbatim), not just the two known points
    (``by_kind`` / ``by_action``). If a new aggregation point ever reflects a
    raw field, this test fails regardless of which field it is.
    """
    sentinel = "ZZ_SENTINEL_LEAK_CANARY_8f3a1c"
    app = _build_test_app()

    # Episodic record: stuff the sentinel into kind, summary, intent_id, actor
    # and payload — every attribute the digest layer could conceivably read.
    poisoned_record = MagicMock(
        timestamp="2026-01-01T00:09:00Z",
        kind=sentinel,
        summary=f"failure {sentinel}",
        intent_id=sentinel,
        actor=sentinel,
        reason=sentinel,
        payload={"actor": sentinel, "reason": sentinel, "capability": sentinel},
    )
    base = list(app.state.persistent_agent.episodic.recent.return_value)
    app.state.persistent_agent.episodic.recent.return_value = base + [poisoned_record]

    # Evolution audit entry: sentinel in action, capability, versions, reason.
    app.state.evolution_audit = [
        {
            "timestamp": "2026-01-01T00:09:30Z",
            "action": sentinel,
            "capability": sentinel,
            "from_version": sentinel,
            "to_version": sentinel,
            "reason": sentinel,
            "actor": sentinel,
            "summary": sentinel,
            "intent_id": sentinel,
        },
    ]

    raw = TestClient(app).get("/api/health/detailed").text

    assert sentinel not in raw, "sentinel leaked somewhere in /health/detailed body"

    # The poisoned records are still counted, just under the catch-all bucket.
    body = json.loads(raw)
    assert body["memory_trends"]["by_kind"].get("other") == 1
    assert body["evolution_audit"]["by_action"].get("other") == 1
    assert body["evolution_audit"]["total"] == 1


# ---------- probe cost bound ---------- #


def test_health_detailed_caches_episodic_scan():
    """A burst of probes must collapse into a single full episodic scan."""
    app = _build_test_app()
    agent = app.state.persistent_agent
    client = TestClient(app)

    client.get("/api/health/detailed")
    client.get("/api/health/detailed")
    client.get("/api/health/detailed")

    # The full-buffer scan (recent(100_000)) must run at most once within the
    # short TTL window — not once per probe.
    big_scans = [
        c for c in agent.episodic.recent.call_args_list
        if c.args and c.args[0] >= 100_000
    ]
    assert len(big_scans) == 1


def test_health_probes_share_episodic_cache():
    """/health and /health/detailed share the cached scan within the TTL."""
    app = _build_test_app()
    agent = app.state.persistent_agent
    client = TestClient(app)

    client.get("/api/health")
    client.get("/api/health/detailed")

    big_scans = [
        c for c in agent.episodic.recent.call_args_list
        if c.args and c.args[0] >= 100_000
    ]
    assert len(big_scans) == 1


# ---------- no agent graceful degradation ---------- #


def test_health_detailed_without_agent():
    """Endpoint should not 500 when persistent_agent is None."""
    app = _build_test_app()
    app.state.persistent_agent = None
    client = TestClient(app)
    resp = client.get("/api/health/detailed")
    assert resp.status_code == 200
    body = resp.json()
    assert body["identity_hash"] == "unavailable"
    assert "recent_audit" not in body
    assert body["memory_trends"]["episodic_count"] == 0
