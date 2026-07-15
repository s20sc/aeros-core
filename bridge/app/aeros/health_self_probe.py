"""health_self_probe — bridge-startup liveness probe for /api/health*.

At bridge startup, call the three health endpoints (basic, detailed,
digest) in-process and record the outcome. The result is stored on
``app.state.health_probe`` so any in-process caller (route handlers,
audit reporters, shadow replay) can see whether the live bridge is
serving the health surface area correctly.

Why this exists
---------------
The health endpoints used to ship without any live in-process caller —
the only "callers" were the test suite and an OpenShell roadmap entry
that hadn't landed yet. That left the endpoints effectively unverified
on every bridge boot. This module wires the endpoints into the lifespan
startup path so each bridge boot exercises them once and records the
result.

Resilience contract
-------------------
* The probe runs **after** every other lifespan step. A probe failure
  (any endpoint raising, returning 5xx-shaped payload, or timing out)
  **must not** block bridge startup — the bridge has to come up so an
  operator can diagnose the probe failure via the very endpoints we
  just probed.
* The probe is bounded by ``_PROBE_TIMEOUT_SECONDS`` per endpoint so a
  hung handler can't stall startup.
* The probe is in-process (no HTTP, no listen port): we call the route
  handler coroutines directly with a synthetic ``Request`` whose
  ``app`` points at the live ``FastAPI`` instance. This avoids the
  network round-trip cost and the "server not listening yet" startup
  ordering trap.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any

from fastapi import FastAPI
from starlette.requests import Request

logger = logging.getLogger(__name__)

#: Per-endpoint timeout. A handler that takes longer than this is
#: recorded as a failure with reason="timeout" — startup continues.
_PROBE_TIMEOUT_SECONDS: float = 5.0

#: The three endpoints covered by the self-probe. Order matters only
#: for log readability: cheapest first (basic → detailed → digest).
_PROBE_ENDPOINTS: tuple[tuple[str, str], ...] = (
    ("/api/health", "get_health"),
    ("/api/health/detailed", "get_health_detailed"),
    ("/api/health/digest", "get_health_digest"),
)


@dataclass
class EndpointProbe:
    """Per-endpoint probe result."""

    name: str
    ok: bool
    latency_ms: float
    status: str
    error: str | None = None
    payload_keys: list[str] = field(default_factory=list)


@dataclass
class HealthProbeReport:
    """Aggregate self-probe result stored on ``app.state.health_probe``."""

    started_at: str
    finished_at: str
    all_ok: bool
    endpoints: list[EndpointProbe]

    def to_dict(self) -> dict[str, Any]:
        return {
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "all_ok": self.all_ok,
            "endpoints": [asdict(ep) for ep in self.endpoints],
        }


def _utcnow_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _is_healthy_payload(endpoint: str, payload: Any) -> bool:
    """Per-endpoint "served correctly" check.

    Each of the three health endpoints advertises health differently:

    * ``/api/health`` and ``/api/health/detailed`` include an explicit
      ``status`` field set to ``"healthy"``.
    * ``/api/health/digest`` does not — it's an analytical surface that
      returns ``summary`` / ``histogram`` / ``time_series`` blocks. The
      probe checks that each of those three blocks is present and is
      a dict (the shape every dashboard relies on).

    A non-dict payload or a missing top-level key for the matching
    endpoint is treated as a failure.
    """
    if not isinstance(payload, dict):
        return False
    if endpoint in ("/api/health", "/api/health/detailed"):
        return payload.get("status") == "healthy"
    if endpoint == "/api/health/digest":
        return (
            isinstance(payload.get("summary"), dict)
            and isinstance(payload.get("histogram"), dict)
            and isinstance(payload.get("time_series"), dict)
        )
    # Unknown endpoint name — treat as failed so a future endpoint
    # addition that doesn't update the probe fails loudly here.
    return False


def _build_synthetic_request(app: FastAPI) -> Request:
    """Construct the minimum-viable ``Request`` the route handlers need.

    The handlers read ``request.app.state`` (and ``request.app`` itself
    for state queries). A bare scope with ``type="http"`` and ``app``
    wired to the live FastAPI instance is enough — no client, no body,
    no headers. We never send this through the network; the route
    handler coroutines are awaited directly in the same event loop.
    """
    scope: dict[str, Any] = {"type": "http", "app": app, "method": "GET"}
    return Request(scope)


async def _probe_one(
    name: str,
    handler_name: str,
    app: FastAPI,
) -> EndpointProbe:
    """Run a single endpoint handler and capture the result."""
    # Late import: avoid a top-level dependency from the package init
    # path on the route module (it pulls FastAPI app + all routers).
    from bridge.app.api import routes as _routes

    handler = getattr(_routes, handler_name, None)
    if handler is None:
        return EndpointProbe(
            name=name,
            ok=False,
            latency_ms=0.0,
            status="missing_handler",
            error=f"route handler {handler_name!r} not found",
        )

    request = _build_synthetic_request(app)
    started = time.perf_counter()
    try:
        payload: dict[str, Any] = await asyncio.wait_for(
            handler(request), timeout=_PROBE_TIMEOUT_SECONDS,
        )
    except TimeoutError:
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        return EndpointProbe(
            name=name,
            ok=False,
            latency_ms=latency_ms,
            status="timeout",
            error=f"exceeded {_PROBE_TIMEOUT_SECONDS}s",
        )
    except Exception as exc:  # noqa: BLE001 — probe must catch everything
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        logger.warning(
            "Health self-probe %s raised: %s", name, exc,
        )
        return EndpointProbe(
            name=name,
            ok=False,
            latency_ms=latency_ms,
            status="exception",
            error=f"{type(exc).__name__}: {exc}",
        )

    latency_ms = round((time.perf_counter() - started) * 1000, 2)
    healthy = _is_healthy_payload(name, payload)
    return EndpointProbe(
        name=name,
        ok=healthy,
        latency_ms=latency_ms,
        status="healthy" if healthy else "unhealthy",
        error=None if healthy else "status != 'healthy'",
        payload_keys=sorted(payload.keys()) if isinstance(payload, dict) else [],
    )


async def run_health_self_probe(app: FastAPI) -> HealthProbeReport:
    """Run the full health self-probe and return the aggregate report.

    Stores the result on ``app.state.health_probe`` so any subsequent
    in-process caller can read it. Failures in individual endpoints do
    not raise — they're captured in the report and the report is still
    returned (and stored) so the operator can see what failed.
    """
    started_at = _utcnow_iso()
    endpoints: list[EndpointProbe] = []
    for name, handler_name in _PROBE_ENDPOINTS:
        endpoints.append(await _probe_one(name, handler_name, app))
    finished_at = _utcnow_iso()
    all_ok = all(ep.ok for ep in endpoints)
    report = HealthProbeReport(
        started_at=started_at,
        finished_at=finished_at,
        all_ok=all_ok,
        endpoints=endpoints,
    )
    # Stash for in-process callers. The route handlers and the audit
    # module both treat ``getattr(state, "health_probe", None)`` as
    # optional, so missing state is fine — the probe just hasn't run.
    try:
        app.state.health_probe = report
    except Exception:  # noqa: BLE001 — state assignment is best-effort
        logger.debug("app.state.health_probe assignment failed; skipping")
    return report


def log_probe_summary(report: HealthProbeReport) -> None:
    """Emit a one-line startup log summarising the probe outcome.

    Separated from ``run_health_self_probe`` so callers can decide
    whether to log at INFO (everything ok) or WARNING (something
    failed) without coupling the probe runner to logging policy.
    """
    ok_count = sum(1 for ep in report.endpoints if ep.ok)
    total = len(report.endpoints)
    line = (
        f"Health self-probe: {ok_count}/{total} endpoints ok "
        f"({', '.join(f'{ep.name}={ep.status}/{ep.latency_ms}ms' for ep in report.endpoints)})"
    )
    if report.all_ok:
        logger.info(line)
    else:
        logger.warning(line)
