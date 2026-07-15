"""Skill: execute_vla_pick — governed closed-loop VLA pick.

Thin wrapper over the shared governed VLA control loop
(:func:`aeros.vla.loop.run_governed_vla_loop`). The loop body — observe →
sidecar inference → clamped apply → repeat, with NaN/inf and malformed-chunk
rejection — is reused by every VLA-ECM; this skill only fixes the default task
string for a pick.

context keys (supplied by VLAPickECM):
  sidecar_url   — base URL of the inference sidecar (required)
  goal_xyz      — [x,y,z] task target for the bounded pick (required)
  max_steps     — inference-loop cap (frequency-bridge outer loop)
  needs_image   — whether to render RGB into the observation (SmolVLA needs it)
  task          — natural-language task string passed to the policy
  sidecar_timeout_s — per-request HTTP timeout
"""

from __future__ import annotations

from aeros.vla.loop import run_governed_vla_loop


async def execute(robot, context: dict) -> dict:
    context.setdefault("task", "pick the object")
    return await run_governed_vla_loop(robot, context)
