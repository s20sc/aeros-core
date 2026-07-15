"""Skill: execute_vla_place_plate — governed closed-loop VLA place (plate).

Thin wrapper over the shared governed VLA control loop
(:func:`aeros.vla.loop.run_governed_vla_loop`). The loop body — observe →
sidecar inference → clamped apply → repeat, with NaN/inf and malformed-chunk
rejection — is reused unchanged; steady placement is governed by the
force/velocity envelope this ECM installs, not by special loop logic.
"""

from __future__ import annotations

from aeros.vla.loop import run_governed_vla_loop


async def execute(robot, context: dict) -> dict:
    context.setdefault("task", "place the plate on the table")
    return await run_governed_vla_loop(robot, context)
