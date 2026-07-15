"""aeros.hardware — real-hardware embodiment adapters.

This package is **optional**. Default `pip install aeros` does NOT
install the Unitree SDK 2 or any vendor-specific RPC client; install
with `pip install aeros[hardware]` to make the real-robot backends
functional. Imports of this top-level package are kept lazy (the
heavy SDKs are only imported when the operator actually constructs
a real-hardware backend) so the bridge process stays cheap for
deployments that only ever run sim or mock backends.

Public surface:

* :class:`RealUnitreeG1Robot` — Robot ABC adapter for a physical
  Unitree G1 humanoid over the official Unitree SDK 2 RPC layer.
  Mirrors :class:`aeros.sim.SimulatedUnitreeG1Robot`'s public surface
  (``move_to``/``apply_twist``/``grasp``/``release``/...) so the bridge
  swaps between sim and real metal by changing one env var
  (``AEROS_ROBOT_BACKEND=g1_real``) without touching governance code.
* :class:`RealUnitreeG1Config` — frozen dataclass carrying connection
  + safety envelope settings for the real G1 backend.
* :class:`RealFrankaRobot` — Robot ABC adapter for a physical Franka
  Panda manipulator over the upstream ``franka_panda`` ROS 2 driver.
  Mirrors :class:`aeros.sim.SimulatedFrankaRobot`'s public surface so
  the bridge swaps between sim and real metal by changing one env var
  (``AEROS_ROBOT_BACKEND=franka_real``).
* :class:`RealFrankaConfig` — frozen dataclass carrying namespace +
  speed-factor + workspace-bounds settings for the Franka real
  backend. :class:`WorkspaceBounds` is the cartesian envelope it
  composes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    # Re-export so type-checkers see the symbols without forcing the
    # SDK-touching submodules to import at runtime. The actual values
    # are resolved lazily via :func:`__getattr__` below.
    from aeros.hardware.franka_real import (
        RealFrankaConfig,
        RealFrankaRobot,
        WorkspaceBounds,
    )
    from aeros.hardware.g1_real import (
        IdentityVerificationError,
        RealUnitreeG1Config,
        RealUnitreeG1Robot,
    )


_LAZY_G1_REAL_ATTRS = frozenset(
    {
        "RealUnitreeG1Config",
        "RealUnitreeG1Robot",
        "HardwareConnectionError",
        "HardwareSDKMissingError",
        "IdentityVerificationError",
    }
)
_LAZY_FRANKA_REAL_ATTRS = frozenset(
    {
        "RealFrankaConfig",
        "RealFrankaRobot",
        "WorkspaceBounds",
    }
)


def __getattr__(name: str) -> Any:
    """Resolve hardware adapter symbols on first access (PEP 562).

    Deferring the submodule import to first attribute access keeps
    ``import aeros.hardware`` viable in a bare-bones install — the
    bridge can probe for the package and surface a clear "install the
    [hardware] extras" error only when an operator actually selected a
    real-hardware backend.
    """
    if name in _LAZY_G1_REAL_ATTRS:
        from aeros.hardware import g1_real as _g1_real

        return getattr(_g1_real, name)
    if name in _LAZY_FRANKA_REAL_ATTRS:
        from aeros.hardware import franka_real as _franka_real

        return getattr(_franka_real, name)
    raise AttributeError(f"module 'aeros.hardware' has no attribute {name!r}")


__all__ = [
    "HardwareConnectionError",
    "HardwareSDKMissingError",
    "IdentityVerificationError",
    "RealFrankaConfig",
    "RealFrankaRobot",
    "RealUnitreeG1Config",
    "RealUnitreeG1Robot",
    "WorkspaceBounds",
]
