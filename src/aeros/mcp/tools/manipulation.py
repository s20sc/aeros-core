"""``aeros_manipulation_grasp`` / ``aeros_manipulation_place`` MCP tools.

`grasp` re-validates the ``object_id`` against the perception-handle
registry (the stale-handle defence). Three failure modes:

* **TTL expired** — handle was minted but the wall-clock window passed.
* **epoch mismatch** — a scene reset has occurred since the handle was
  minted; the binding is no longer trustworthy.
* **unknown object_id** — the handle was never minted (or already
  evicted by prune).

All three return ``status: governance_denied`` with
``alternative_hints: ["re-run aeros_perception_locate"]`` so the LLM
client re-plans cleanly.

`place` accepts a workspace-bounded `target`; the bridge clamps
against the robot config (the strict-schema gate enforces 3-float vector
length here so the bridge never sees a malformed payload).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from aeros.mcp.envelope import governance_denied
from aeros.mcp.intent_builder import build_intent
from aeros.mcp.tools import add_registrar
from aeros.mcp.tools._common import envelope_from_intent_response, skill_output

if TYPE_CHECKING:
    from aeros.mcp.server import AerosMcpServer

CAPABILITY_GRASP = "manipulation.grasp"
CAPABILITY_PLACE = "manipulation.place"


def register(server: AerosMcpServer) -> None:
    """Attach grasp + place tools to ``server.mcp``."""

    @server.mcp.tool()
    async def aeros_manipulation_grasp(object_id: str) -> dict[str, Any]:
        """Grasp the object referred to by ``object_id``.

        ``object_id`` must come from a recent
        ``aeros_perception_locate`` call. The MCP server validates the
        handle's TTL + perception_epoch before forwarding to the bridge.
        Stale or unknown handles return ``governance_denied`` with the
        hint to re-run perception.
        """
        server.charge_call()

        if not isinstance(object_id, str) or not object_id.strip():
            return server.envelope(
                governance_denied(
                    f"object_id must be a non-empty string; got {object_id!r}",
                )
            )

        handle, cause = server.perception_state.lookup(object_id)
        if handle is None:
            return server.envelope(
                governance_denied(
                    (
                        f"perception handle {object_id!r} is stale (cause: {cause})"
                        if cause == "stale_object_handle"
                        else (
                            f"perception handle {object_id!r} is unknown — "
                            "the binding was never issued or has been evicted"
                        )
                    ),
                    alternative_hints=["re-run aeros_perception_locate"],
                )
            )

        intent = build_intent(
            capability=CAPABILITY_GRASP,
            parameters={
                "object_id": object_id,
                "object_class": handle.object_class,
                "object_x": handle.pose[0],
                "object_y": handle.pose[1],
                "object_z": handle.pose[2],
            },
            goal_description=f"grasp {handle.object_class} ({object_id})",
            world_state={
                "object_id": object_id,
                "object_class": handle.object_class,
                "perception_epoch": handle.perception_epoch,
            },
        )
        response = await server.transport.post("/api/intent", intent)
        raw = skill_output(response, CAPABILITY_GRASP)
        success_data = {
            "success": bool(raw.get("success", True)),
            "grasp_force_n": float(raw.get("grasp_force_n", 0.0) or 0.0),
            "object_id": object_id,
            "execution_id": response.get("execution_id"),
        }
        envelope = envelope_from_intent_response(
            response,
            capability=CAPABILITY_GRASP,
            success_data=success_data,
            fallback_explanation=f"grasp of {handle.object_class} not executed",
        )
        return server.envelope(envelope)

    @server.mcp.tool()
    async def aeros_manipulation_place(target: list[float]) -> dict[str, Any]:
        """Place the currently-grasped object at the workspace point ``target``.

        Args:
            target: exactly 3 floats — `[x, y, z]` world-frame point.
                The bridge clamps against the workspace bounds.

        Returns the unified envelope. On success, ``data``
        carries `success`, `actual_xyz`, `released`.
        """
        server.charge_call()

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

        intent = build_intent(
            capability=CAPABILITY_PLACE,
            parameters={
                "target_x": xyz[0],
                "target_y": xyz[1],
                "target_z": xyz[2],
            },
            goal_description=f"place at ({xyz[0]:.2f}, {xyz[1]:.2f}, {xyz[2]:.2f})",
            world_state={"requested_target": list(xyz)},
        )
        response = await server.transport.post("/api/intent", intent)
        raw = skill_output(response, CAPABILITY_PLACE)

        actual_xyz_raw = raw.get("actual_xyz") or list(xyz)
        try:
            actual_xyz = [
                float(actual_xyz_raw[0]),
                float(actual_xyz_raw[1]),
                float(actual_xyz_raw[2]),
            ]
        except (TypeError, ValueError, IndexError):
            actual_xyz = list(xyz)

        success_data = {
            "success": bool(raw.get("success", True)),
            "actual_xyz": actual_xyz,
            "released": bool(raw.get("released", True)),
            "execution_id": response.get("execution_id"),
        }
        envelope = envelope_from_intent_response(
            response,
            capability=CAPABILITY_PLACE,
            success_data=success_data,
            fallback_explanation=f"manipulation.place at {xyz!r} not executed",
        )
        return server.envelope(envelope)

    _ = aeros_manipulation_grasp, aeros_manipulation_place


add_registrar(register)


__all__ = ["CAPABILITY_GRASP", "CAPABILITY_PLACE", "register"]
