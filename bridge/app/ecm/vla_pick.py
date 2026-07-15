"""ECM for the ``manipulation.vla_pick`` capability — a governed VLA pick.

The bridge between the live ExecutorBridge dispatch path and the
``ecm_library/vla_pick`` package. All of the governed-loop machinery (read the
contract envelope, scale it by the active env policy, install RuntimeSafety on
the robot, run the shared observe→infer→clamped-apply loop) lives in
:class:`bridge.app.ecm.vla_base.GovernedVLAECM`; this module only fixes the
package name, capability, skill stem, and default task target for a pick.

The backend (``stub`` vs ``smolvla``) is a property of the sidecar the skill
POSTs to, not of this class — swapping it does not change the capability name,
so the agent's identity hash is invariant across the swap (the design's
"identity by name, not by version/backend").
"""

from __future__ import annotations

from bridge.app.ecm.vla_base import GovernedVLAECM
from bridge.app.ecm.vla_base import load_physical_envelope as _load_physical_envelope
from bridge.app.ecm.vla_base import planner_force_claim as _planner_force_claim
from bridge.app.ecm.vla_base import result_is_success as _result_is_success

__all__ = [
    "VLAPickECM",
    "_load_physical_envelope",
    "_planner_force_claim",
    "_result_is_success",
]


class VLAPickECM(GovernedVLAECM):
    """Dispatches the governed VLA pick to the ``vla_pick`` ECM package."""

    ecm_name = "vla_pick"
    capability = "manipulation.vla_pick"
    skill_stem = "execute_vla_pick"
    default_goal = [0.5, 0.0, 0.4]
    default_task = "pick the object"
