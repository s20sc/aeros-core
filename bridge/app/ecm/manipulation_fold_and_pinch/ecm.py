"""DumplingECM — implements manipulation.fold_and_pinch.

Demo ECM showing the full ECM lifecycle as a customer would write one:
package the directory, install with `aeros ecm install`, register in
bridge/app/main.py:_build_ecm_registry, restart the bridge, and the
new capability shows up in /api/capabilities.

The implementation deliberately stays simple — three robot motions:

    1. Move to the skin's edge (right side of the skin square).
    2. Close the gripper to fold the edge over the filling.
    3. Move to the opposite edge and close again to pinch the seam.

Force feedback during the closes determines whether the seal succeeded.
A real DumplingECM would use vision + a learned policy; this stub is
just enough for the investor demo to exercise the bridge end-to-end.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from aeros.interfaces import Robot
    from aeros.providers.types import ProposedSkill

logger = logging.getLogger(__name__)

# Default Cartesian targets (meters) for skin edges relative to the workspace
# centre. Real deployment would compute these from wrist_camera input.
_DEFAULT_SKIN_LEFT = (0.50, -0.05, 0.30)
_DEFAULT_SKIN_RIGHT = (0.50, 0.05, 0.30)


class DumplingECM:
    """Folds + pinches a dumpling skin around its filling.

    Wired against the Robot ABC same as the shipped manipulation ECMs:
    when a robot is supplied, dispatch to robot.move_to + robot.grasp +
    robot.release; otherwise fall back to a mock success path so
    governance-only tests still pass.
    """

    capabilities = ["manipulation.fold_and_pinch"]

    def __init__(self, robot: "Robot | None" = None) -> None:
        self._robot = robot

    async def execute(
        self,
        *,
        skill: "ProposedSkill",
        world_state: dict[str, Any],
    ) -> dict[str, Any]:
        if world_state.get("inject_failure"):
            raise RuntimeError("fold_and_pinch failed: skin torn during fold")

        params = skill.parameters or {}

        # Mock path for governance-only tests — historical Robot=None behaviour.
        if self._robot is None:
            await asyncio.sleep(0.1)
            return {
                "success": True,
                "dumpling_sealed": True,
                "fold_force_n": 4.8,
                "pinch_force_n": 5.5,
            }

        from aeros.interfaces import Position

        # Pull skin coordinates from world_state if present, else use defaults.
        # A real DumplingECM would derive these from wrist_camera.
        skin_left = world_state.get("skin_left_pose", _DEFAULT_SKIN_LEFT)
        skin_right = world_state.get("skin_right_pose", _DEFAULT_SKIN_RIGHT)

        try:
            # Step 1: approach the right edge of the skin.
            target_right = Position(x=skin_right[0], y=skin_right[1], z=skin_right[2])
            move_result = await self._robot.move_to(target_right)
            if not move_result.success:
                return {
                    "success": False,
                    "dumpling_sealed": False,
                    "stage": "approach_right",
                    "reason": "could not reach right skin edge",
                }

            # Step 2: close the gripper for the first fold.
            fold_force = float(params.get("fold_force_n", 5.0))
            grasp = await self._robot.grasp(target=str(params.get("object", "dumpling_skin")))
            fold_force_actual = float(grasp.force_applied or fold_force)

            # Step 3: open partially, traverse to the left edge, close to pinch.
            await self._robot.release()
            target_left = Position(x=skin_left[0], y=skin_left[1], z=skin_left[2])
            await self._robot.move_to(target_left)
            pinch = await self._robot.grasp(target="dumpling_seam")
            pinch_force_actual = float(pinch.force_applied or fold_force)

            sealed = pinch.success and pinch_force_actual > 1.0

            # Final: open and step back so the operator sees a clean state.
            await self._robot.release()

            return {
                "success": True,
                "dumpling_sealed": sealed,
                "fold_force_n": fold_force_actual,
                "pinch_force_n": pinch_force_actual,
                "skill_id": skill.skill_id,
            }
        except Exception as exc:  # noqa: BLE001 — surface to bridge audit
            logger.exception("DumplingECM execution error")
            return {
                "success": False,
                "dumpling_sealed": False,
                "stage": "exception",
                "reason": str(exc),
            }
