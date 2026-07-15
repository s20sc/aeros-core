"""Same-process MuJoCo loader + step helper for the AEROS sim layer.

Borrowing from dimos' `simulation/mujoco/model.py` shape but without the
subprocess split — that lands in the 4b iteration. For 4a, MuJoCo runs in
the same Python process as the AEROS bridge: simpler to reason about, and
a sim crash is recoverable via the systemd-managed bridge restart.

Typical usage from a Robot ABC implementation:

    rt = MuJoCoRuntime.from_path("/path/to/scene.xml")
    rt.reset()
    while not done:
        rt.set_ctrl(joint_target_qpos)
        rt.step(n=20)              # advance 20 mj_step calls
        state = rt.read_state()    # qpos, qvel, time

The runtime is intentionally minimal — no IK, no Rerun, no robot-specific
knowledge. Higher-level code (SimulatedFrankaRobot) composes the runtime
with IK + Rerun helpers added in 4a-2 / 4a-3.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import mujoco
    from numpy.typing import NDArray

logger = logging.getLogger(__name__)


class MuJoCoLoadError(RuntimeError):
    """Raised when MuJoCo fails to load or compile a model."""


@dataclass(frozen=True)
class SimState:
    """A snapshot of the MuJoCo data fields the AEROS robot interface reads.

    Frozen so callers can pass it around safely between async tasks; new
    snapshots are produced by `MuJoCoRuntime.read_state()` on demand.
    """

    time: float
    qpos: NDArray[np.float64]
    qvel: NDArray[np.float64]
    ctrl: NDArray[np.float64]


class MuJoCoRuntime:
    """Thread-safe wrapper over a MuJoCo `MjModel` + `MjData` pair.

    All mutating operations (step, set_ctrl, set_qpos, reset) acquire the
    same lock so the eventual Rerun bridge / Robot interface methods can be
    called from any asyncio task without racing the step loop.

    The runtime imports `mujoco` lazily inside the constructor so importing
    `aeros.sim` from a non-sim install (no mujoco wheel) does not error.
    """

    def __init__(self, model: mujoco.MjModel) -> None:
        import mujoco  # local import keeps top-level cheap.

        self._mj = mujoco
        self._model = model
        self._data = mujoco.MjData(model)
        self._lock = threading.RLock()
        logger.info(
            "MuJoCoRuntime ready: nq=%d nv=%d nu=%d timestep=%g",
            model.nq,
            model.nv,
            model.nu,
            float(model.opt.timestep),
        )

    # ----- factory constructors ----- #

    @classmethod
    def from_path(cls, xml_path: str | Path) -> MuJoCoRuntime:
        """Compile an MJCF/URDF file into a MuJoCo model and wrap it."""
        try:
            import mujoco
        except ImportError as exc:  # pragma: no cover — only hit without the sim extra
            raise MuJoCoLoadError(
                "mujoco not installed; install with `pip install -e .[sim]`",
            ) from exc

        path = Path(xml_path)
        if not path.exists():
            raise MuJoCoLoadError(f"model file not found: {path}")

        try:
            model = mujoco.MjModel.from_xml_path(str(path))
        except Exception as exc:  # mujoco raises ValueError on parse errors
            raise MuJoCoLoadError(f"failed to compile {path}: {exc}") from exc
        return cls(model)

    @classmethod
    def from_xml_string(cls, xml: str) -> MuJoCoRuntime:
        """Compile an inline MJCF string. Useful for tests."""
        try:
            import mujoco
        except ImportError as exc:  # pragma: no cover
            raise MuJoCoLoadError(
                "mujoco not installed; install with `pip install -e .[sim]`",
            ) from exc

        try:
            model = mujoco.MjModel.from_xml_string(xml)
        except Exception as exc:
            raise MuJoCoLoadError(f"failed to compile inline xml: {exc}") from exc
        return cls(model)

    # ----- read-only accessors ----- #

    @property
    def model(self) -> mujoco.MjModel:
        """Underlying MjModel; treat as read-only outside this class."""
        return self._model

    @property
    def data(self) -> mujoco.MjData:
        """Underlying MjData; mutate only via the dedicated setters below."""
        return self._data

    @property
    def timestep(self) -> float:
        return float(self._model.opt.timestep)

    @property
    def nq(self) -> int:
        return int(self._model.nq)

    @property
    def nv(self) -> int:
        return int(self._model.nv)

    @property
    def nu(self) -> int:
        return int(self._model.nu)

    # ----- mutating helpers (lock-protected) ----- #

    def reset(self) -> None:
        """Reset `data` to the model's keyframe-0 (or zero) initial state."""
        with self._lock:
            self._mj.mj_resetData(self._model, self._data)

    def set_qpos(self, qpos: NDArray[np.float64]) -> None:
        """Overwrite the joint position vector. Length must equal `nq`."""
        if qpos.shape != (self._model.nq,):
            raise ValueError(
                f"qpos shape mismatch: expected ({self._model.nq},), got {qpos.shape}",
            )
        with self._lock:
            self._data.qpos[:] = qpos
            self._mj.mj_forward(self._model, self._data)

    def set_ctrl(self, ctrl: NDArray[np.float64]) -> None:
        """Set actuator command vector. Length must equal `nu`."""
        if ctrl.shape != (self._model.nu,):
            raise ValueError(
                f"ctrl shape mismatch: expected ({self._model.nu},), got {ctrl.shape}",
            )
        with self._lock:
            self._data.ctrl[:] = ctrl

    def step(self, n: int = 1) -> None:
        """Advance the simulator `n` mj_step calls (default 1)."""
        if n < 1:
            return
        with self._lock:
            for _ in range(n):
                self._mj.mj_step(self._model, self._data)

    def forward(self) -> None:
        """Recompute derived quantities (xpos, xquat, sensordata) without
        integrating dynamics. Used when a caller wrote qpos directly and
        wants the body / sensor frames updated for visualisation without
        letting gravity + contact forces overwrite the prescribed pose."""
        with self._lock:
            self._mj.mj_forward(self._model, self._data)

    def step_for(self, duration_s: float) -> None:
        """Advance for approximately `duration_s` wall-clock seconds of sim time."""
        n = max(1, int(round(duration_s / self.timestep)))
        self.step(n=n)

    # ----- read state ----- #

    def read_state(self) -> SimState:
        """Return an immutable copy of the current sim state."""
        with self._lock:
            return SimState(
                time=float(self._data.time),
                qpos=np.array(self._data.qpos, copy=True),
                qvel=np.array(self._data.qvel, copy=True),
                ctrl=np.array(self._data.ctrl, copy=True),
            )

    def body_xpos(self, body_name: str) -> NDArray[np.float64]:
        """Forward-kinematic xyz position of a named body in world frame."""
        bid = self._mj.mj_name2id(self._model, self._mj.mjtObj.mjOBJ_BODY, body_name)
        if bid < 0:
            raise KeyError(f"unknown body name: {body_name!r}")
        with self._lock:
            self._mj.mj_forward(self._model, self._data)
            return np.array(self._data.xpos[bid], copy=True)

    def site_xpos(self, site_name: str) -> NDArray[np.float64]:
        """Forward-kinematic xyz position of a named site (often the EE point)."""
        sid = self._mj.mj_name2id(self._model, self._mj.mjtObj.mjOBJ_SITE, site_name)
        if sid < 0:
            raise KeyError(f"unknown site name: {site_name!r}")
        with self._lock:
            self._mj.mj_forward(self._model, self._data)
            return np.array(self._data.site_xpos[sid], copy=True)
