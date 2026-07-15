"""``aeros_navigation_move_to`` MCP tool.

Single user-level intent: drive the base / arm endpoint to a target
point in the workspace.

Strict-schema gate:
    * ``target`` is exactly 3 floats; lists of other lengths are
      rejected by FastMCP before this body ever runs.
    * ``velocity_envelope`` is non-negative; the bridge clamps it
      against the robot config before dispatch.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from aeros.mcp.envelope import governance_denied
from aeros.mcp.intent_builder import build_intent
from aeros.mcp.tools import add_registrar
from aeros.mcp.tools._common import envelope_from_intent_response, skill_output

if TYPE_CHECKING:
    from aeros.mcp.server import AerosMcpServer

CAPABILITY = "navigation.move_to"


def register(server: AerosMcpServer) -> None:
    """Attach ``aeros_navigation_move_to`` to ``server.mcp``."""

    @server.mcp.tool()
    async def aeros_navigation_move_to(
        target: list[float],
        velocity_envelope: float = 0.3,
    ) -> dict[str, Any]:
        """Move the robot to ``target`` with the given velocity bound.

        Args:
            target: exactly 3 floats — `[x, y, z]` world-frame point.
            velocity_envelope: maximum velocity (units depend on
                backend; clamped to the robot config at the bridge).
                Must be >= 0.

        Returns the unified envelope. On success, ``data``
        carries `arrived`, `position_error_m`, `duration_s`.
        """
        server.charge_call()

        # Strict-shape gate. FastMCP enforces the array type via the
        # type hint; we still validate length + value range here so a
        # client that bypasses the schema (e.g. by sending raw JSON-RPC)
        # cannot drive the bridge with an under/over-length vector.
        if not isinstance(target, list) or len(target) != 3:
            return server.envelope(
                governance_denied(
                    f"target must be exactly 3 floats; got {target!r}",
                )
            )
        try:
            xyz = (float(target[0]), float(target[1]), float(target[2]))
        except (TypeError, ValueError):
            return server.envelope(
                governance_denied(
                    f"target components must be numeric; got {target!r}",
                )
            )
        if not isinstance(velocity_envelope, (int, float)) or float(velocity_envelope) < 0:
            return server.envelope(
                governance_denied(
                    f"velocity_envelope must be a non-negative number; got {velocity_envelope!r}",
                )
            )

        intent = build_intent(
            capability=CAPABILITY,
            parameters={
                "target_x": xyz[0],
                "target_y": xyz[1],
                "target_z": xyz[2],
                "velocity_envelope": float(velocity_envelope),
            },
            goal_description=f"move to ({xyz[0]:.2f}, {xyz[1]:.2f}, {xyz[2]:.2f})",
            world_state={"requested_target": list(xyz)},
        )
        response = await server.transport.post("/api/intent", intent)
        raw = skill_output(response, CAPABILITY)

        success_data = {
            "arrived": bool(raw.get("arrived", True)),
            "position_error_m": float(raw.get("position_error_m", 0.0) or 0.0),
            "duration_s": float(raw.get("duration_s", 0.0) or 0.0),
            "execution_id": response.get("execution_id"),
        }
        envelope = envelope_from_intent_response(
            response,
            capability=CAPABILITY,
            success_data=success_data,
            fallback_explanation=f"navigation.move_to to {xyz!r} not executed",
        )
        return server.envelope(envelope)

    _ = aeros_navigation_move_to


add_registrar(register)


__all__ = ["CAPABILITY", "register"]
