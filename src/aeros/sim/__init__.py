"""AEROS embedded simulation + visualization layer.

Inspired by the dimos architecture (subprocess-isolated MuJoCo + Rerun bridge)
but simplified to live in the same process as the AEROS bridge for the 4a MVP.
A future 4b iteration will move MuJoCo into a watchdog-managed subprocess.

Public surface:
    MuJoCoRuntime  — model + data wrapper with step loop and state read helpers
    SimulatedFrankaRobot / SimulatedUnitreeG1Robot / SimulatedUnitreeGo2Robot
    RerunBridge   — push pose / joints / camera into Rerun

PEP 562 lazy load (the ECM-versioning policy): the heavy mujoco + rerun-sdk imports
live inside the per-submodule import on first attribute access, so
``import aeros.sim`` (or anything that just touches the package, e.g.
``from aeros.sim.X import Y`` where Y is not mujoco-bound) works under
the default ``pip install aeros`` without the ``[sim]`` extra. Attribute
access that *does* need mujoco raises ``ModuleNotFoundError`` from the
underlying import as expected.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

__all__ = [
    "IKConvergenceError",
    "IKResult",
    "MuJoCoLoadError",
    "MuJoCoRuntime",
    "RerunBridge",
    "RerunConfig",
    "SimulatedFrankaRobot",
    "SimulatedUnitreeG1Robot",
    "SimulatedUnitreeGo2Robot",
    "solve_position_ik",
]


if TYPE_CHECKING:
    from aeros.sim.franka_robot import SimulatedFrankaRobot
    from aeros.sim.g1_robot import SimulatedUnitreeG1Robot
    from aeros.sim.go2_robot import SimulatedUnitreeGo2Robot
    from aeros.sim.ik import IKConvergenceError, IKResult, solve_position_ik
    from aeros.sim.mujoco_runtime import MuJoCoLoadError, MuJoCoRuntime
    from aeros.sim.rerun_bridge import RerunBridge, RerunConfig


_LAZY: dict[str, tuple[str, str]] = {
    "SimulatedFrankaRobot": ("aeros.sim.franka_robot", "SimulatedFrankaRobot"),
    "SimulatedUnitreeG1Robot": ("aeros.sim.g1_robot", "SimulatedUnitreeG1Robot"),
    "SimulatedUnitreeGo2Robot": ("aeros.sim.go2_robot", "SimulatedUnitreeGo2Robot"),
    "IKConvergenceError": ("aeros.sim.ik", "IKConvergenceError"),
    "IKResult": ("aeros.sim.ik", "IKResult"),
    "solve_position_ik": ("aeros.sim.ik", "solve_position_ik"),
    "MuJoCoLoadError": ("aeros.sim.mujoco_runtime", "MuJoCoLoadError"),
    "MuJoCoRuntime": ("aeros.sim.mujoco_runtime", "MuJoCoRuntime"),
    "RerunBridge": ("aeros.sim.rerun_bridge", "RerunBridge"),
    "RerunConfig": ("aeros.sim.rerun_bridge", "RerunConfig"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        module_name, attr = _LAZY[name]
        import importlib

        module = importlib.import_module(module_name)
        return getattr(module, attr)
    raise AttributeError(f"module 'aeros.sim' has no attribute {name!r}")
