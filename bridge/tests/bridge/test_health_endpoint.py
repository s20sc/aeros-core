"""Tests for GET /api/health endpoint."""
from __future__ import annotations

import threading
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from bridge.app.api.routes import router


def _build_test_app() -> FastAPI:
    """Build a minimal FastAPI app with the router and enough state."""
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
    # Minimal PersistentAgent mock
    agent = MagicMock()
    agent.identity_hash = "abc123" * 10
    agent.identity_drift.return_value = 0.0
    agent.episodic.recent.return_value = []
    app.state.persistent_agent = agent
    app.state.evolution_audit = []
    app.state.registered_capabilities = list(app.state.active_ecm_versions.keys())
    return app


def test_health_returns_healthy():
    app = _build_test_app()
    client = TestClient(app)
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "healthy"
    assert "uptime_seconds" in body
    assert isinstance(body["uptime_seconds"], float)
    assert body["uptime_seconds"] >= 0


def test_health_returns_ecm_list():
    app = _build_test_app()
    client = TestClient(app)
    resp = client.get("/api/health")
    body = resp.json()
    ecm_list = body["ecm_list"]
    assert isinstance(ecm_list, list)
    assert len(ecm_list) == 4
    caps = {e["capability"] for e in ecm_list}
    assert "perception.locate_object" in caps
    assert "manipulation.grasp" in caps


def test_health_returns_runtime_safety_metrics():
    app = _build_test_app()
    client = TestClient(app)
    resp = client.get("/api/health")
    body = resp.json()
    metrics = body["runtime_safety_metrics"]
    assert isinstance(metrics, dict)
    assert "emergency_stop" in metrics
    assert "intent" in metrics


def test_health_returns_identity():
    app = _build_test_app()
    client = TestClient(app)
    resp = client.get("/api/health")
    body = resp.json()
    assert body["identity_hash"] == ("abc123" * 10)[:16]
    assert body["identity_drift"] == 0.0


def test_health_returns_version():
    """GET /api/health must include a 'version' field."""
    app = _build_test_app()
    client = TestClient(app)
    resp = client.get("/api/health")
    body = resp.json()
    assert "version" in body
    assert isinstance(body["version"], str)
    assert len(body["version"]) > 0


def test_health_returns_robot_backend():
    app = _build_test_app()
    client = TestClient(app)
    resp = client.get("/api/health")
    body = resp.json()
    assert body["robot_backend"] == "MockRobot"


def test_health_uptime_increases():
    import time
    app = _build_test_app()
    client = TestClient(app)
    r1 = client.get("/api/health").json()
    time.sleep(0.1)
    r2 = client.get("/api/health").json()
    assert r2["uptime_seconds"] >= r1["uptime_seconds"]
