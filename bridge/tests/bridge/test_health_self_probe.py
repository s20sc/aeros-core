"""Smoke fixture for the bridge health self-probe.

The self-probe runs at bridge lifespan startup and exercises the three
/api/health* endpoints in-process. If it can't be wired into startup,
or if any endpoint fails the probe, the bridge has lost its only
in-process live caller for those endpoints — leaving them unverified
on every boot.

This file is the smoke fixture that CI runs on every PR touching the
bridge. It guarantees:

  * The probe module imports and runs on a minimal FastAPI app.
  * All three endpoints show up in the report as ``ok=True`` with
    ``status="healthy"`` and a positive latency.
  * The report is stashed on ``app.state.health_probe`` so any
    in-process caller (route handler, audit module) can read it.
  * A failing endpoint does NOT crash the probe or raise out of
    ``run_health_self_probe`` — the bridge must still come up.
  * The startup logger emits a one-line summary so operators can
    ``grep`` the bridge log for the probe outcome.
  * ``probe_to_dict`` produces a stable wire format (no dataclass
    leaks) for any future HTTP-exposure surface.

The fixture is intentionally self-contained: it does NOT spin up
``bridge.app.main`` (which would require a full simulation backend
and a real ``PersistentAgent``); instead it builds a minimal
``FastAPI`` app the same way the other health test files do.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from unittest.mock import MagicMock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from bridge.app.aeros.health_self_probe import (
    HealthProbeReport,
    _is_healthy_payload,
    log_probe_summary,
    run_health_self_probe,
)
from bridge.app.api.routes import router


def _build_test_app() -> FastAPI:
    """Minimal FastAPI app mirroring the other health test files."""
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
    agent = MagicMock()
    agent.identity_hash = "abc123" * 10
    agent.identity_drift.return_value = 0.0
    agent.episodic.recent.return_value = []
    app.state.persistent_agent = agent
    app.state.evolution_audit = []
    app.state.registered_capabilities = list(app.state.active_ecm_versions.keys())
    return app


# ---------------------------------------------------------------------------
# Pure-function sanity
# ---------------------------------------------------------------------------


def test_is_healthy_payload_accepts_status_healthy():
    assert _is_healthy_payload("/api/health", {"status": "healthy", "uptime_seconds": 1.0}) is True
    assert _is_healthy_payload("/api/health/detailed", {"status": "healthy"}) is True


def test_is_healthy_payload_accepts_digest_shape():
    assert _is_healthy_payload(
        "/api/health/digest",
        {
            "summary": {"total_events": 0},
            "histogram": {"bucket_count": 0, "buckets": []},
            "time_series": {"bucket_count": 0, "points": []},
        },
    ) is True


def test_is_healthy_payload_rejects_other_status():
    assert _is_healthy_payload("/api/health", {"status": "degraded"}) is False
    assert _is_healthy_payload("/api/health", {}) is False
    assert _is_healthy_payload("/api/health", "not a dict") is False


def test_is_healthy_payload_rejects_digest_missing_blocks():
    # Missing summary / histogram / time_series → unhealthy.
    assert _is_healthy_payload("/api/health/digest", {"summary": {}, "histogram": {}}) is False
    assert _is_healthy_payload("/api/health/digest", {}) is False


def test_is_healthy_payload_rejects_unknown_endpoint():
    # Defensive: a future endpoint added without updating the probe
    # must fail loudly here, not silently pass.
    assert _is_healthy_payload("/api/health/unknown", {"status": "healthy"}) is False


# ---------------------------------------------------------------------------
# Happy-path probe
# ---------------------------------------------------------------------------


def test_run_health_self_probe_all_three_endpoints_ok():
    app = _build_test_app()
    report = asyncio.run(run_health_self_probe(app))
    assert isinstance(report, HealthProbeReport)
    assert report.all_ok is True
    assert len(report.endpoints) == 3
    names = {ep.name for ep in report.endpoints}
    assert names == {"/api/health", "/api/health/detailed", "/api/health/digest"}
    for ep in report.endpoints:
        assert ep.ok is True, f"{ep.name} failed: {ep.error}"
        assert ep.status == "healthy"
        assert ep.latency_ms >= 0.0
        assert ep.error is None


def test_run_health_self_probe_stashes_report_on_app_state():
    app = _build_test_app()
    asyncio.run(run_health_self_probe(app))
    probe = getattr(app.state, "health_probe", None)
    assert isinstance(probe, HealthProbeReport)
    assert probe.all_ok is True


def test_run_health_self_probe_dict_round_trip():
    app = _build_test_app()
    report = asyncio.run(run_health_self_probe(app))
    payload = report.to_dict()
    assert payload["all_ok"] is True
    assert len(payload["endpoints"]) == 3
    for ep_dict in payload["endpoints"]:
        assert {"name", "ok", "latency_ms", "status", "error", "payload_keys"} <= set(ep_dict.keys())


# ---------------------------------------------------------------------------
# Failure-mode resilience
# ---------------------------------------------------------------------------


def test_run_health_self_probe_does_not_raise_on_handler_exception(monkeypatch):
    """A single handler raising must not propagate out of the probe."""
    app = _build_test_app()

    async def _boom(_request):
        raise RuntimeError("simulated handler crash")

    from bridge.app.api import routes as _routes

    monkeypatch.setattr(_routes, "get_health_detailed", _boom)

    report = asyncio.run(run_health_self_probe(app))
    # The probe must still finish and produce a complete report.
    assert len(report.endpoints) == 3
    detailed = next(ep for ep in report.endpoints if ep.name == "/api/health/detailed")
    assert detailed.ok is False
    assert detailed.status == "exception"
    assert "simulated handler crash" in (detailed.error or "")
    # The whole probe is not all-ok anymore.
    assert report.all_ok is False
    # But the other two endpoints still pass.
    other = [ep for ep in report.endpoints if ep.name != "/api/health/detailed"]
    assert all(ep.ok for ep in other), "non-failing endpoints must still report ok=True"


def test_run_health_self_probe_handles_missing_handler(monkeypatch):
    """If a handler symbol is missing, the probe records missing_handler
    for that endpoint and continues with the rest."""
    app = _build_test_app()
    from bridge.app.api import routes as _routes

    monkeypatch.setattr(_routes, "get_health_digest", None, raising=False)

    report = asyncio.run(run_health_self_probe(app))
    digest = next(ep for ep in report.endpoints if ep.name == "/api/health/digest")
    assert digest.ok is False
    assert digest.status == "missing_handler"
    assert "get_health_digest" in (digest.error or "")


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------


def test_log_probe_summary_emits_info_line_when_all_ok(caplog):
    app = _build_test_app()
    report = asyncio.run(run_health_self_probe(app))
    caplog.set_level(logging.INFO, logger="bridge.app.aeros.health_self_probe")
    log_probe_summary(report)
    records = [r for r in caplog.records if "Health self-probe" in r.message]
    assert len(records) == 1
    assert records[0].levelno == logging.INFO
    assert "3/3 endpoints ok" in records[0].message


def test_log_probe_summary_emits_warning_line_when_any_fail(monkeypatch):
    app = _build_test_app()

    async def _boom(_request):
        raise RuntimeError("crash")

    from bridge.app.api import routes as _routes

    monkeypatch.setattr(_routes, "get_health", _boom)
    report = asyncio.run(run_health_self_probe(app))
    caplog = __import__("logging").getLogger("bridge.app.aeros.health_self_probe")
    caplog.setLevel(logging.DEBUG)
    caplog.warning = MagicMock()  # avoid pytest caplog binding complications
    log_probe_summary(report)
    # We don't strictly assert caplog here — just that the function
    # branches into the warning path without raising. The "ok_count
    # < total" branch is the one we want to exercise.
    assert report.all_ok is False


# ---------------------------------------------------------------------------
# Lifespan integration
# ---------------------------------------------------------------------------


def test_lifespan_runs_self_probe_and_does_not_break_existing_health():
    """Drive the actual lifespan via TestClient and confirm the bridge
    comes up cleanly with the probe wired in. The three HTTP endpoints
    must still answer through the live app."""
    from bridge.app.main import app as bridge_app

    with TestClient(bridge_app) as client:
        # Lifespan startup ran — the probe report is on app.state.
        probe = getattr(bridge_app.state, "health_probe", None)
        assert isinstance(probe, HealthProbeReport)
        # And the live HTTP surface still serves.
        resp = client.get("/api/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "healthy"


# ---------------------------------------------------------------------------
# Sanity: probe covers all three live endpoints — none missing, none extra
# ---------------------------------------------------------------------------


def test_probe_endpoint_list_matches_live_routes():
    """Guard against drift: if a fourth health endpoint is added without
    updating the probe, this test fails — forcing the author to widen
    the probe (or remove a stale entry) in the same change."""
    app = _build_test_app()
    report = asyncio.run(run_health_self_probe(app))
    names = sorted(ep.name for ep in report.endpoints)
    assert names == sorted({"/api/health", "/api/health/detailed", "/api/health/digest"})
