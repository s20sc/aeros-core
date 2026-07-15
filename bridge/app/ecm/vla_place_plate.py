"""ECM for the ``manipulation.vla_place_plate`` capability — a governed VLA place.

The bridge between the live ExecutorBridge dispatch path and the
``ecm_library/vla_place_plate`` package. All of the governed-loop machinery
lives in :class:`bridge.app.ecm.vla_base.GovernedVLAECM`; this module only fixes
the package name, capability, skill stem, and default placement target. The
steady, low-velocity placement envelope is declared in the package's
``ecm-contract.yaml`` and installed as the RuntimeSafety clamp.

The backend (``stub`` vs ``smolvla``) is a property of the sidecar the skill
POSTs to, not of this class — swapping it leaves the capability name (and thus
the agent's identity hash) unchanged.
"""

from __future__ import annotations

from bridge.app.ecm.vla_base import GovernedVLAECM


class VLAPlacePlateECM(GovernedVLAECM):
    """Dispatches the governed VLA place to the ``vla_place_plate`` ECM package."""

    ecm_name = "vla_place_plate"
    capability = "manipulation.vla_place_plate"
    skill_stem = "execute_vla_place_plate"
    default_goal = [0.45, 0.12, 0.30]
    default_task = "place the plate on the table"
