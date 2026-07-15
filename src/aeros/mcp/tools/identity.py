"""``aeros_identity_hash`` MCP tool.

Read-only Belief-2 receipt — let a verifying party confirm the robot
they're interrogating is the one they expect. Pulls from
``GET /api/agent/identity``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from aeros.mcp.envelope import executed, governance_denied
from aeros.mcp.tools import add_registrar

if TYPE_CHECKING:
    from aeros.mcp.server import AerosMcpServer


def register(server: AerosMcpServer) -> None:
    """Attach ``aeros_identity_hash`` to ``server.mcp``."""

    @server.mcp.tool()
    async def aeros_identity_hash() -> dict[str, Any]:
        """Return the bridge's identity-hash receipt.

        Output ``data`` carries ``{identity_hash, identity_drift,
        manifest, backend, episodic_count}``. ``identity_drift`` should
        always be 0.0 by construction; non-zero is a callable bug.
        """
        server.charge_call()
        try:
            payload = await server.transport.get("/api/agent/identity")
        except Exception as exc:  # noqa: BLE001
            return server.envelope(
                governance_denied(f"identity read failed: {exc}"),
            )

        return server.envelope(
            executed(
                {
                    "identity_hash": payload.get("identity_hash"),
                    "identity_drift": payload.get("identity_drift"),
                    "manifest": payload.get("manifest") or {},
                    "backend": payload.get("backend"),
                    "episodic_count": payload.get("episodic_count"),
                }
            )
        )

    _ = aeros_identity_hash


add_registrar(register)


__all__ = ["register"]
