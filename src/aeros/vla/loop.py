"""Shared governed VLA control loop reused by every VLA-ECM skill.

The control loop lives in the skill process; inference does not. Each step the
loop observes the robot, POSTs the observation to the inference sidecar (a
separate process — stub or SmolVLA), receives a low-level action chunk, and
feeds every action through ``robot.apply()``. ``apply()`` clamps each action
against the RuntimeSafety envelope the VLA-ECM installed from its contract, so
the policy's raw output can never drive the motors past the declared force /
velocity / workspace bounds.

Every VLA-ECM (``vla_pick``, ``vla_pour_water``, ``vla_place_plate``,
``vla_place_bowl``) shares this loop: they differ only in their declared
physical envelope and their task target, not in how the closed loop is
governed. The skill files under ``ecm_library/<name>/skills/`` are thin
wrappers that call :func:`run_governed_vla_loop`.

context keys (supplied by the ECM):
  sidecar_url   — base URL of the inference sidecar (required)
  goal_xyz      — [x,y,z] task target for the bounded skill (required)
  max_steps     — inference-loop cap (frequency-bridge outer loop)
  needs_image   — whether to render RGB into the observation (SmolVLA needs it)
  task          — natural-language task string passed to the policy
  sidecar_timeout_s — per-request HTTP timeout
"""

from __future__ import annotations

import logging
import math
import os
from typing import Any

from aeros.vla.client import VLASidecarClient

logger = logging.getLogger(__name__)

_DEFAULT_MAX_STEPS = 8


def validate_chunk(chunk: object) -> str | None:
    """Return a reason string if the sidecar's action chunk breaks the wire
    contract, else None.

    A malformed / empty chunk must NOT be scored as a successful governed
    episode: it applied no clamped action and carries no proof the safety
    envelope bit, so the loop treats it as a failed episode rather than silently
    returning success on a ``{"done": true}`` with nothing actuated. The wire
    contract is ``{"actions": [[vx,vy,vz,...], ...] (>=1, each >=3 finite),
    "server_pid": int, "done": bool, "backend": str}``.
    """
    if not isinstance(chunk, dict):
        return "malformed_response"
    pid = chunk.get("server_pid")
    if not isinstance(pid, int) or isinstance(pid, bool):
        # server_pid is stamped by the out-of-process sidecar; its absence means
        # the response did not come through the governed inference boundary.
        return "missing_server_pid"
    actions = chunk.get("actions")
    if actions is None:
        return "missing_actions"
    if not isinstance(actions, list) or len(actions) == 0:
        return "empty_actions"
    for action in actions:
        if not isinstance(action, (list, tuple)) or len(action) < 3:
            return "malformed_action"
        if not all(
            isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
            for x in action
        ):
            return "non_finite_action"
    return None


async def run_governed_vla_loop(robot: Any, context: dict[str, Any]) -> dict[str, Any]:
    """Run the observe → sidecar-inference → clamped-apply closed loop.

    Returns the episode result dict every VLA-ECM consumes. Identical control
    semantics for every VLA skill — the per-skill difference is the contract
    envelope installed on ``robot`` before this runs and the ``goal_xyz`` /
    ``task`` carried in ``context``.
    """
    sidecar_url: str | None = context.get("sidecar_url")
    if not sidecar_url:
        logger.error("run_governed_vla_loop: no sidecar_url in context")
        return {"status": "failed", "reason": "no_sidecar_url"}

    goal_xyz = context.get("goal_xyz")
    max_steps = int(context.get("max_steps", _DEFAULT_MAX_STEPS))
    needs_image = bool(context.get("needs_image", False))
    task = str(context.get("task", "perform the task"))
    # The governed capability is the authoritative trajectory-family signal for
    # the stub backend (the brain's route, not the free-text object string).
    capability = context.get("capability")
    timeout_s = float(context.get("sidecar_timeout_s", 30.0))

    client = VLASidecarClient(sidecar_url, timeout_s=timeout_s)
    skill_pid = os.getpid()

    loop_iterations = 0
    apply_calls = 0
    clamped_actions = 0
    violations: dict[str, int] = {}
    sidecar_pids: set[int] = set()
    backend_name: str | None = None
    done = False
    malformed_reason: str | None = None
    ee_trace: list[list[float]] = []
    # Per-apply proposed action ([vx,vy,vz,wx,wy,wz]) the backend emitted, before
    # the linear clamp — the angular slots [3:6] carry the pour wrist rotation, so
    # the governed trace can prove a pour tilts rather than reaches straight.
    action_trace: list[list[float]] = []

    logger.info(
        "run_governed_vla_loop: starting governed loop (max_steps=%d, goal=%s)",
        max_steps,
        goal_xyz,
    )

    for step in range(max_steps):
        loop_iterations += 1
        obs = await robot.observe(with_image=needs_image)
        obs["goal_xyz"] = goal_xyz
        obs["task"] = task
        obs["capability"] = capability
        obs["step"] = step

        chunk = client.infer(obs)
        malformed_reason = validate_chunk(chunk)
        if malformed_reason is not None:
            logger.warning(
                "run_governed_vla_loop: malformed action chunk (%s) at step %d: %r",
                malformed_reason,
                step,
                chunk,
            )
            break

        backend_name = chunk.get("backend", backend_name)
        sidecar_pids.add(int(chunk["server_pid"]))

        # Frequency bridge: consume each low-level action in the chunk at the
        # controller's rate, each one mediated by the governed apply().
        for action in chunk["actions"]:
            res = await robot.apply(action)
            apply_calls += 1
            ee_trace.append(res["ee_xyz"])
            action_trace.append([float(x) for x in res.get("proposed_action", action)])
            if res.get("clamped"):
                clamped_actions += 1
                v = res.get("violation")
                if v:
                    violations[v] = violations.get(v, 0) + 1

        if chunk.get("done"):
            done = True
            break

    out_of_process = bool(sidecar_pids) and skill_pid not in sidecar_pids

    if malformed_reason is not None:
        status = "failed"
    elif done:
        status = "success"
    else:
        status = "timeout"

    result = {
        "status": status,
        "done": done,
        "loop_iterations": loop_iterations,
        "apply_calls": apply_calls,
        "clamped_actions": clamped_actions,
        "any_clamped": clamped_actions > 0,
        "violations": violations,
        "backend": backend_name,
        "sidecar_pids": sorted(sidecar_pids),
        "skill_pid": skill_pid,
        "out_of_process": out_of_process,
        "final_ee_xyz": ee_trace[-1] if ee_trace else None,
        "ee_trace": ee_trace,
        "action_trace": action_trace,
    }
    if malformed_reason is not None:
        result["reason"] = malformed_reason
    return result
