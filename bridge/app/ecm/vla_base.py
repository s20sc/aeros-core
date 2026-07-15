"""Shared base for every governed VLA-ECM.

A VLA-ECM bridges the live ExecutorBridge dispatch path to an
``ecm_library/<name>`` package. On ``execute`` it:

1. reads the physical envelope (``max_force_n`` / ``max_velocity_ms`` /
   ``workspace_bounds``) declared in ``ecm_library/<name>/ecm-contract.yaml``,
   tightened by the planner-side ``skill.contract.perm.physical.max_force_n``
   when present;
2. scales the force / velocity bounds by the active env policy
   (``max_force_mult`` / ``max_speed_mult``) — the same intent→runtime clamp
   formula the rest of the stack uses — and **installs** the resulting
   RuntimeSafety envelope on the robot, so every ``robot.apply()`` this episode
   is clamped to it;
3. loads and runs the package's skill (whose ``execute(robot, context)`` body
   delegates to the shared :func:`aeros.vla.loop.run_governed_vla_loop` closed
   loop) via the shared ECMLoader.

Subclasses fix the package name, the capability namespace, the skill stem, and
the default task target. The backend (``stub`` vs ``smolvla``) is a property of
the sidecar the skill POSTs to, not of the ECM class — swapping it does not
change the capability name, so the agent's identity hash (which hashes
capability names only) is invariant across the swap.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from aeros.ecm.loader import ECMLoader

if TYPE_CHECKING:
    from aeros.providers.types import ProposedSkill

logger = logging.getLogger(__name__)

# repo_root/ecm_library — vla_base.py is at bridge/app/ecm/vla_base.py.
_DEFAULT_ECM_ROOT = Path(__file__).resolve().parents[3] / "ecm_library"

_DEFAULT_SIDECAR_URL = "http://127.0.0.1:8900"
# Conservative fall-backs when the manifest omits a field. Force matches the
# RuntimeSafety construction default; velocity/workspace mirror the Franka
# defaults so an under-specified manifest still clamps.
_FALLBACK_MAX_FORCE_N = 20.0
_FALLBACK_MAX_VELOCITY_MS = 1.5
_FALLBACK_WORKSPACE = {"x": (-0.6, 0.6), "y": (-0.6, 0.6), "z": (0.0, 1.3)}


def load_physical_envelope(ecm_root: Path, ecm_name: str) -> dict[str, Any]:
    """Read the declared physical envelope from a package's contract manifest."""
    contract_path = ecm_root / ecm_name / "ecm-contract.yaml"
    try:
        with open(contract_path) as fh:
            contract = yaml.safe_load(fh) or {}
    except FileNotFoundError:
        logger.warning(
            "%s: contract manifest not found at %s; using fallbacks", ecm_name, contract_path
        )
        contract = {}
    physical = ((contract.get("permissions") or {}).get("physical")) or {}
    raw_ws = physical.get("workspace_bounds") or {}
    workspace = (
        {axis: (float(raw_ws[axis][0]), float(raw_ws[axis][1])) for axis in ("x", "y", "z")}
        if all(axis in raw_ws for axis in ("x", "y", "z"))
        else dict(_FALLBACK_WORKSPACE)
    )
    return {
        "max_force_n": float(physical.get("max_force_n", _FALLBACK_MAX_FORCE_N)),
        "max_velocity_ms": float(physical.get("max_velocity_ms", _FALLBACK_MAX_VELOCITY_MS)),
        "workspace_bounds": workspace,
    }


def result_is_success(result: dict[str, Any]) -> bool:
    """A governed VLA episode is a success only when the loop completed without a
    malformed-response reason AND at least one action was actually pushed through
    the clamped ``apply()`` channel.

    A ``{"done": true}`` chunk that carried no actions (or a malformed/empty
    chunk) applies nothing — ``apply_calls == 0`` — and proves no clamp ever ran,
    so it must not be scored as success even though its status maps to a bare
    timeout. This is the gate that stops an empty chunk from masquerading as a
    governed episode.
    """
    if result.get("reason"):
        return False
    if result.get("status") not in ("success", "timeout"):
        return False
    try:
        return int(result.get("apply_calls", 0)) > 0
    except (TypeError, ValueError):
        return False


def planner_force_claim(skill: ProposedSkill | Any) -> float | None:
    """Return ``skill.contract.perm.physical.max_force_n`` if the planner claimed one."""
    contract = getattr(skill, "contract", None)
    perm = getattr(contract, "perm", None)
    physical = getattr(perm, "physical", None)
    value = getattr(physical, "max_force_n", None)
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


class GovernedVLAECM:
    """Base ECM for a governed VLA skill running the shared closed loop.

    Subclasses set the class attributes ``ecm_name`` (the ``ecm_library``
    package), ``capability`` (the namespaced capability), ``skill_stem`` (the
    skill file under ``skills/``), ``default_goal`` (the bounded task target when
    the world state supplies none), and ``default_task`` (the policy task
    string).

    Parameters:
      robot: Robot ABC backend. ``None`` keeps governance-only mock behaviour.
      ecm_root: ECM library root (defaults to the repo's ``ecm_library``).
      sidecar_url: inference sidecar base URL. Falls back to
        ``$AEROS_VLA_SIDECAR_URL`` then ``http://127.0.0.1:8900``. Tests
        override per-call via ``world_state['vla_sidecar_url']``.
      backend: nominal backend label (``stub`` / ``smolvla``). Purely
        informational — the live backend is whatever the sidecar serves;
        ``needs_image`` is derived from it so SmolVLA gets an RGB frame.
        Backend does NOT enter the capability identity.
    """

    ecm_name: str
    capability: str
    skill_stem: str
    default_goal: list[float] = [0.5, 0.0, 0.4]
    default_task: str = "perform the task"

    def __init__(
        self,
        robot: Any | None = None,
        *,
        ecm_root: str | Path | None = None,
        sidecar_url: str | None = None,
        backend: str = "stub",
    ) -> None:
        self._robot = robot
        self._ecm_root = Path(ecm_root) if ecm_root is not None else _DEFAULT_ECM_ROOT
        self._sidecar_url = sidecar_url or os.environ.get(
            "AEROS_VLA_SIDECAR_URL", _DEFAULT_SIDECAR_URL
        )
        self.backend = backend
        self._loader = ECMLoader(self._ecm_root)
        self._skill_execute: Any | None = None  # lazy-loaded skill entrypoint

    @property
    def capabilities(self) -> list[str]:
        return [self.capability]

    def _skill_entrypoint(self) -> Any:
        if self._skill_execute is None:
            loaded = self._loader.load(self.ecm_name)
            entry = (loaded.get("skills") or {}).get(self.skill_stem)
            if not entry or entry.get("module") is None:
                raise RuntimeError(f"{self.ecm_name}: skill {self.skill_stem!r} failed to load")
            module = entry["module"]
            if not hasattr(module, "execute"):
                raise RuntimeError(f"{self.ecm_name}: skill {self.skill_stem!r} has no execute()")
            self._skill_execute = module.execute
        return self._skill_execute

    def _install_envelope(
        self, skill: ProposedSkill | Any, world_state: dict[str, Any]
    ) -> dict[str, Any]:
        """Build the env-scaled RuntimeSafety envelope and install it on the robot."""
        # Deferred so importing this ECM (and bridge.app.main) does not pull
        # numpy on a bare-bones [bridge,mcp,providers] install — RuntimeSafety
        # imports numpy at module top. The VLA loop path needs it anyway.
        from aeros.governance.runtime_safety import RuntimeSafety

        envelope = load_physical_envelope(self._ecm_root, self.ecm_name)

        # Tighten the force claim with the planner's contract value if stricter.
        base_force = envelope["max_force_n"]
        planner_force = planner_force_claim(skill)
        if planner_force is not None:
            base_force = min(base_force, planner_force)

        force_mult = 1.0
        speed_mult = 1.0
        env_name = world_state.get("env") or world_state.get("env_policy")
        env_resolved = None
        if env_name:
            from bridge.app.aeros.env_policy import EnvPolicyRegistry

            policy = EnvPolicyRegistry.from_yaml().get(str(env_name))
            force_mult = float(policy.max_force_mult)
            speed_mult = float(policy.max_speed_mult)
            env_resolved = policy.name

        force_limit_n = base_force * force_mult
        max_velocity_ms = envelope["max_velocity_ms"] * speed_mult

        safety = RuntimeSafety(
            force_limit_n=force_limit_n,
            max_velocity_ms=max_velocity_ms,
            workspace_bounds=envelope["workspace_bounds"],
        )
        # configure_safety is the contract surface for installing an envelope;
        # require it so we never run a VLA loop against an unclamped backend.
        if not hasattr(self._robot, "configure_safety"):
            raise RuntimeError(
                f"{self.ecm_name} requires a robot with configure_safety()/apply() — "
                "the low-level governed channel",
            )
        self._robot.configure_safety(safety)
        return {
            "env": env_resolved,
            "manifest_max_force_n": envelope["max_force_n"],
            "force_mult": force_mult,
            "speed_mult": speed_mult,
            "force_limit_n": force_limit_n,
            "max_velocity_ms": max_velocity_ms,
        }

    async def execute(
        self,
        *,
        skill: ProposedSkill | Any,
        world_state: dict[str, Any],
    ) -> dict[str, Any]:
        if self._robot is None:
            # Governance-only path (no sim backend) — deterministic mock.
            return {"status": "mock", "success": True, "backend": "mock", "mock": True}

        envelope_info = self._install_envelope(skill, world_state)

        params = getattr(skill, "parameters", None) or {}
        goal_xyz = world_state.get("goal_xyz") or params.get("goal_xyz") or list(self.default_goal)
        sidecar_url = world_state.get("vla_sidecar_url") or self._sidecar_url
        needs_image = self.backend == "smolvla" or bool(world_state.get("needs_image"))

        context: dict[str, Any] = {
            **world_state,
            "sidecar_url": sidecar_url,
            "goal_xyz": list(goal_xyz),
            "needs_image": needs_image,
            # The trajectory family is driven by this ECM's capability (the
            # governance route) and its semantic task — NOT the bare object
            # label the planner passed (a "bottle" object on the pour capability
            # must still pour). An explicit world_state task wins for callers
            # that supply one; the object stays available as a parameter hint.
            "task": str(world_state.get("task") or self.default_task),
            "capability": self.capability,
        }
        # world_state wins (operator override), then the planner-declared
        # skill parameter — the same precedence goal_xyz uses above. The
        # contract advertises max_steps, so a planner-supplied value must
        # not be silently ignored.
        if "max_steps" in world_state:
            context["max_steps"] = int(world_state["max_steps"])
        elif "max_steps" in params:
            context["max_steps"] = int(params["max_steps"])

        skill_execute = self._skill_entrypoint()
        result = await skill_execute(self._robot, context)

        result["capability"] = self.capability
        result["nominal_backend"] = self.backend
        result["envelope"] = envelope_info
        result["success"] = result_is_success(result)
        return result
