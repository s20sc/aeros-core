"""``aeros_governance_status`` MCP tool.

Composite read-only summary of "what is the governance layer doing
right now". Pulls from three bridge endpoints in parallel:

    * ``GET /api/agent/persona/adaptive`` — persona overlay + freeze
      state + recent persona_adaptation rows.
    * ``GET /api/evolution/active`` — active ECM version per capability.
    * ``GET /api/capabilities`` — current capability set (lets the
      LLM client compare against its cached whitelist).

``active_ecm_versions`` is redacted for non-localhost transport
(the reconnaissance gate). The localhost-default
posture means the redaction kicks in only when the operator has
explicitly enabled streamable-http on a non-loopback bind.

``last_verdict`` is best-effort: peek the most recent ``intent``-kind
audit row via ``GET /api/audit/recent`` and surface its decision
verdict. If no such row exists we surface ``null`` (rather than a
guess) so the LLM client can tell "no traffic" from "denied".
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from aeros.mcp.envelope import executed, governance_denied
from aeros.mcp.tools import add_registrar

if TYPE_CHECKING:
    from aeros.mcp.server import AerosMcpServer

_REDACTED = {"redacted": True}


def register(server: AerosMcpServer) -> None:
    """Attach ``aeros_governance_status`` to ``server.mcp``."""

    @server.mcp.tool()
    async def aeros_governance_status() -> dict[str, Any]:
        """Return a snapshot of governance / persona / ECM state.

        Read-only tool. Composite of three bridge endpoints; surfaces
        ``last_verdict`` from the audit chain when one is observable.
        ``active_ecm_versions`` redacts to ``{"redacted": true}`` for
        non-localhost MCP clients.
        """
        server.charge_call()

        try:
            persona_adaptive = await server.transport.get("/api/agent/persona/adaptive")
            active_versions = await server.transport.get("/api/evolution/active")
            capabilities = await server.transport.get("/api/capabilities")
            audit = await server.transport.get("/api/audit/recent", params={"limit": 20})
        except Exception as exc:  # noqa: BLE001 — surface as denied for the LLM
            return server.envelope(
                governance_denied(
                    f"governance read failed: {exc}",
                )
            )

        last_verdict = _last_verdict(audit)

        if server.is_local_transport:
            ecm_versions: dict[str, Any] = dict(active_versions or {})
        else:
            ecm_versions = dict(_REDACTED)

        return server.envelope(
            executed(
                {
                    "last_verdict": last_verdict,
                    "persona_adaptive": persona_adaptive or {},
                    "active_ecm_versions": ecm_versions,
                    "registered_capabilities": list((capabilities or {}).get("capabilities") or []),
                    # Governance rule introspection is not yet exposed by
                    # the bridge; carry an empty list so the schema stays
                    # stable and future bridges can fill it (a minor version
                    # bump on additive tool output is allowed).
                    "governance_active_rules": [],
                }
            )
        )

    _ = aeros_governance_status


def _last_verdict(audit: dict[str, Any] | None) -> str | None:
    """Pull the most recent intent's verdict from the audit window.

    The bridge records intents as ``kind="intent"`` with the verdict in
    ``payload.verdict`` (per ``_run_intent_through_pipeline``). The
    window is iterated newest-last; we walk backwards for the first
    hit. Returns ``None`` when no intent row is present.
    """
    if not audit:
        return None
    events = audit.get("events") or []
    for evt in reversed(events):
        if evt.get("kind") != "intent":
            continue
        payload = evt.get("payload") or {}
        verdict = payload.get("verdict")
        if isinstance(verdict, str):
            return verdict
    return None


add_registrar(register)


__all__ = ["register"]
