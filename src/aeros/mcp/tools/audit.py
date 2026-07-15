"""``aeros_audit_chain_query`` MCP tool.

Read-only audit-chain surface for compliance reviews. Two modes:

    * ``execution_id`` given — fetch the full trace via
      ``GET /api/execution/{execution_id}/trace``.
    * ``execution_id`` absent — slice the last ``last_n`` events via
      ``GET /api/audit/recent?limit=N``.

The MCP server never reads the agent's episodic memory directly —
every audit read flows through the bridge HTTP boundary so the
identity-hash invariance gate (the identity-hash invariant) stays observable.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from aeros.mcp.envelope import executed, governance_denied
from aeros.mcp.tools import add_registrar

if TYPE_CHECKING:
    from aeros.mcp.server import AerosMcpServer


def register(server: AerosMcpServer) -> None:
    """Attach ``aeros_audit_chain_query`` to ``server.mcp``."""

    @server.mcp.tool()
    async def aeros_audit_chain_query(
        last_n: int = 10,
        execution_id: str | None = None,
    ) -> dict[str, Any]:
        """Read recent audit events or one execution's full trace.

        Args:
            last_n: number of events to fetch when ``execution_id`` is
                omitted. Clamped to ``[1, 1000]`` by the bridge.
            execution_id: when given, fetch the full trace for that
                execution instead of the recent window.

        Returns the unified envelope; ``data`` carries
        either ``{"events": [...]}`` for the window mode or
        ``{"execution_id": ..., "combined_trace": [...]}`` for the
        single-execution mode.
        """
        server.charge_call()

        if not isinstance(last_n, int) or last_n <= 0:
            return server.envelope(
                governance_denied(
                    f"last_n must be a positive integer; got {last_n!r}",
                )
            )

        if execution_id:
            try:
                trace = await server.transport.get(f"/api/execution/{execution_id}/trace")
            except Exception as exc:  # noqa: BLE001
                return server.envelope(
                    governance_denied(
                        f"trace lookup for {execution_id!r} failed: {exc}",
                    )
                )
            return server.envelope(
                executed(
                    {
                        "execution_id": execution_id,
                        "status": trace.get("status"),
                        "combined_trace": trace.get("combined_trace") or [],
                    }
                )
            )

        try:
            payload = await server.transport.get("/api/audit/recent", params={"limit": last_n})
        except Exception as exc:  # noqa: BLE001
            return server.envelope(
                governance_denied(
                    f"audit/recent lookup failed: {exc}",
                )
            )

        return server.envelope(
            executed(
                {
                    "events": payload.get("events") or [],
                    "returned": payload.get("returned", 0),
                    "limit": payload.get("limit", last_n),
                    "identity_hash": payload.get("identity_hash"),
                }
            )
        )

    _ = aeros_audit_chain_query


add_registrar(register)


__all__ = ["register"]
