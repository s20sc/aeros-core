"""ECM for the ``manipulation.vla_pour_water`` capability — a governed VLA pour.

The bridge between the live ExecutorBridge dispatch path and the
``ecm_library/vla_pour_water`` package. All of the governed-loop machinery lives
in :class:`bridge.app.ecm.vla_base.GovernedVLAECM`; this module only fixes the
package name, capability, skill stem, and default pour target. The conservative
force/velocity envelope for a controlled tilt-and-pour is declared in the
package's ``ecm-contract.yaml`` and installed as the RuntimeSafety clamp.

The backend (``stub`` vs ``smolvla``) is a property of the sidecar the skill
POSTs to, not of this class — swapping it leaves the capability name (and thus
the agent's identity hash) unchanged.
"""

from __future__ import annotations

from bridge.app.ecm.vla_base import GovernedVLAECM


class VLAPourWaterECM(GovernedVLAECM):
    """Dispatches the governed VLA pour to the ``vla_pour_water`` ECM package."""

    ecm_name = "vla_pour_water"
    capability = "manipulation.vla_pour_water"
    skill_stem = "execute_vla_pour_water"
    default_goal = [0.5, 0.0, 0.35]
    default_task = "pour water from the bottle into the cup"
