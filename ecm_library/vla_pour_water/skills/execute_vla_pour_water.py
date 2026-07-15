"""Skill: execute_vla_pour_water — governed closed-loop VLA pour.

Thin wrapper over the shared governed VLA control loop
(:func:`aeros.vla.loop.run_governed_vla_loop`). The loop body — observe →
sidecar inference → clamped apply → repeat, with NaN/inf and malformed-chunk
rejection — is reused unchanged; pouring is governed by the conservative
force/velocity envelope this ECM installs, not by special loop logic.
"""

from __future__ import annotations

from aeros.vla.loop import run_governed_vla_loop


async def execute(robot, context: dict) -> dict:
    context.setdefault("task", "pour water from the bottle into the cup")
    return await run_governed_vla_loop(robot, context)
