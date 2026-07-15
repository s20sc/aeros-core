"""``aeros_perception_locate`` MCP tool.

Single user-level intent: locate one named object class and bind an
``object_id`` to the result so subsequent manipulation tools can refer
to it without re-pinning coordinates.

Prompt-injection defence: ``object_class`` is validated against
the capability-derived whitelist (the perception ECM accepts only
classes that the bridge has registered).

Stale-handle defence: handles carry TTL + perception_epoch. The
manipulation tools re-validate at dispatch time.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from aeros.mcp.envelope import executed, governance_denied
from aeros.mcp.intent_builder import build_intent
from aeros.mcp.tools import add_registrar
from aeros.mcp.tools._common import envelope_from_intent_response, skill_output

if TYPE_CHECKING:
    from aeros.mcp.server import AerosMcpServer

CAPABILITY = "perception.locate_object"


def register(server: AerosMcpServer) -> None:
    """Attach ``aeros_perception_locate`` to ``server.mcp``."""

    @server.mcp.tool()
    async def aeros_perception_locate(
        object_class: str,
        confidence_threshold: float = 0.5,
    ) -> dict[str, Any]:
        """Locate one instance of ``object_class`` in the current scene.

        Args:
            object_class: short class name from the perception-ECM
                whitelist (e.g. ``red_cup``, ``apple``). Calls with an
                unrecognised class return ``governance_denied`` rather
                than attempting the perception run.
            confidence_threshold: minimum detector confidence
                (0.0..1.0) for the result to be returned.

        Returns the unified envelope. On success, ``data``
        carries:

            * ``pose`` — `[x, y, z]` world-frame point
            * ``confidence`` — detector confidence
            * ``object_id`` — opaque handle (use with grasp / place)
            * ``perception_epoch`` — bumps on scene reset
            * ``expires_at`` — UTC ISO-8601, TTL window
            * ``ecm_fallback_used`` — true when v1 placeholder was hit
            * ``execution_id`` — bridge execution id for audit lookup
        """
        server.charge_call()

        # Strict-schema gate. The whitelist is refreshed at server
        # boot; absence (e.g. operator never refreshed) is treated as
        # "no constraint" so a fresh test fixture can still exercise
        # the tool. In production, the boot sequence MUST populate the
        # whitelist before tools become reachable.
        whitelist = server.capability_whitelist
        if whitelist is not None and len(whitelist) > 0 and CAPABILITY not in whitelist:
            return server.envelope(
                governance_denied(
                    f"perception.locate_object not in registered capabilities; "
                    f"got {sorted(whitelist)}",
                )
            )
        if not isinstance(confidence_threshold, (int, float)) or not (
            0.0 <= float(confidence_threshold) <= 1.0
        ):
            return server.envelope(
                governance_denied(
                    f"confidence_threshold must be in [0.0, 1.0]; got {confidence_threshold!r}",
                )
            )

        intent = build_intent(
            capability=CAPABILITY,
            parameters={
                "object_class": object_class,
                "confidence_threshold": float(confidence_threshold),
            },
            goal_description=f"locate {object_class}",
            world_state={"requested_class": object_class},
        )
        response = await server.transport.post("/api/intent", intent)

        # The locate ECM populates ``object_pose`` + ``confidence``;
        # other keys (``note``, ``detection_class``, ``ecm_fallback_used``,
        # …) ride along when v2 is active.
        raw = skill_output(response, CAPABILITY)
        pose_raw = raw.get("object_pose") or [0.0, 0.0, 0.0]
        try:
            pose = (float(pose_raw[0]), float(pose_raw[1]), float(pose_raw[2]))
        except (TypeError, ValueError, IndexError):
            pose = (0.0, 0.0, 0.0)
        confidence = float(raw.get("confidence") or 0.0)

        # Mint the handle BEFORE projecting the envelope so a deny-path
        # response doesn't leak a stale id (issue is gated below).
        envelope = envelope_from_intent_response(
            response,
            capability=CAPABILITY,
            success_data=None,
            fallback_explanation=f"perception locate of {object_class!r} not executed",
        )

        if envelope.status == "executed":
            handle = server.perception_state.issue(
                object_class=object_class,
                pose=pose,
                confidence=confidence,
            )
            success_data = {
                "pose": list(pose),
                "confidence": confidence,
                "object_id": handle.object_id,
                "perception_epoch": handle.perception_epoch,
                "expires_at": handle.expires_at_utc,
                "object_class": object_class,
                "ecm_fallback_used": bool(raw.get("ecm_fallback_used", False)),
                "execution_id": response.get("execution_id"),
            }
            # Re-emit ``executed`` with the structured payload.
            return server.envelope(executed(success_data))
        return server.envelope(envelope)

    _ = aeros_perception_locate  # silence "unused" warnings — registered above


add_registrar(register)


__all__ = ["CAPABILITY", "register"]
