# Copyright 2025-2026 Dimensional Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Borrowed from dimos commit a035fb3
# (https://github.com/dimensionalOS/dimos/blob/main/dimos/simulation/mujoco/policy.py)
# and adapted to AEROS. Class structure preserved verbatim where
# possible; the InputController Protocol is replaced by a concrete
# in-process TwistCommand (no shared memory). The G1 observation
# layout, action_scale, drift_compensation, and gait_freq constants
# are kept at dimos's tested values — the bundled policy weights at
# bridge/configs/g1_policy.onnx were trained against them.
"""ONNX locomotion controllers for MuJoCo-backed sim robots.

Two layers:

* :class:`OnnxController` — abstract base. Loads a policy via
  ``onnxruntime``, hooks itself into MuJoCo through
  ``mujoco.set_mjcb_control(self.get_control)``, and steps the policy
  every ``n_substeps`` ticks (i.e. ``ctrl_dt = sim_dt * n_substeps``).
  Subclasses fill in :meth:`get_obs` for their morphology.

* :class:`G1OnnxController` — concrete G1 implementation. Builds the
  103-dim observation (linear vel + gyro + gravity + 3-d Twist command
  + 29 joint angles + 29 joint velocities + 29 last-action + 4-d gait
  phase) and updates the bipedal gait phase after each control step.

Twist commands flow in via :class:`TwistCommand`, a thread-safe
holder for ``(vx, vy, vyaw)`` plus an absolute deadline. Past the
deadline :meth:`TwistCommand.get_command` returns zeros, so a
forgotten ``apply_twist`` does not let the robot drift indefinitely.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from threading import Lock
from typing import Any

import mujoco
import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray


class TwistCommand:
    """Thread-safe holder for a (vx, vy, vyaw) command with a deadline.

    This replaces dimos's ``InputController`` Protocol. Callers set
    the command via :meth:`set` and the policy reads via
    :meth:`get_command`; reads past the deadline return zeros so a
    forgotten setter does not cause the robot to keep walking.

    Forward velocity is ``+x`` in the pelvis frame; ``+y`` is to the
    robot's left. ``vyaw`` is the body-frame yaw rate. Units: m/s and
    rad/s. The G1 policy was trained with command magnitudes ≤1.
    """

    def __init__(self) -> None:
        self._lock = Lock()
        self._command = np.zeros(3, dtype=np.float32)
        self._deadline_monotonic = 0.0

    def set(self, vx: float, vy: float, vyaw: float, duration_s: float) -> None:
        """Set the command, valid for ``duration_s`` seconds from now."""
        with self._lock:
            self._command[:] = (vx, vy, vyaw)
            self._deadline_monotonic = time.monotonic() + duration_s

    def clear(self) -> None:
        """Force the command back to zero immediately."""
        with self._lock:
            self._command[:] = 0.0
            self._deadline_monotonic = 0.0

    def get_command(self) -> NDArray[np.float32]:
        """Return the current 3-d command, zeros if past the deadline.

        The returned array is a fresh copy — the policy can mutate it
        (dimos's G1 obs builder applies drift compensation in-place
        on the returned array) without affecting future reads.
        """
        with self._lock:
            if time.monotonic() >= self._deadline_monotonic:
                return np.zeros(3, dtype=np.float32)
            return self._command.copy()


class OnnxController(ABC):
    """Abstract base: load an ONNX policy + step it via MuJoCo's control callback."""

    def __init__(
        self,
        policy_path: str,
        default_angles: NDArray[Any],
        n_substeps: int,
        action_scale: float,
        twist: TwistCommand,
        ctrl_dt: float | None = None,
        drift_compensation: list[float] | None = None,
    ) -> None:
        self._output_names = ["continuous_actions"]
        self._policy = ort.InferenceSession(policy_path, providers=ort.get_available_providers())

        self._action_scale = action_scale
        self._default_angles = default_angles
        self._last_action = np.zeros_like(default_angles, dtype=np.float32)

        self._counter = 0
        self._n_substeps = n_substeps
        self._twist = twist

        self._drift_compensation = np.array(drift_compensation or [0.0, 0.0, 0.0], dtype=np.float32)

        # ctrl_dt is kept on the instance because subclasses (G1) read
        # it for gait-phase update. It is otherwise unused at this
        # layer.
        self._ctrl_dt = ctrl_dt

    @abstractmethod
    def get_obs(self, model: mujoco.MjModel, data: mujoco.MjData) -> NDArray[np.float32]:
        """Return the morphology-specific observation vector."""

    def get_control(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        """MuJoCo control callback. Runs the policy every ``n_substeps`` ticks."""
        self._counter += 1
        if self._counter % self._n_substeps == 0:
            obs = self.get_obs(model, data)
            onnx_input = {"obs": obs.reshape(1, -1)}
            onnx_pred = self._policy.run(self._output_names, onnx_input)[0][0]
            self._last_action = onnx_pred.copy()
            data.ctrl[:] = onnx_pred * self._action_scale + self._default_angles
            self._post_control_update()

    def _post_control_update(self) -> None:  # noqa: B027
        """Hook for subclass state updates after each policy tick."""


class G1OnnxController(OnnxController):
    """Unitree G1 humanoid: 103-dim obs, 29-dim action, bipedal gait phase.

    The policy expects sensors named ``local_linvel_pelvis``,
    ``gyro_pelvis``, and a site named ``imu_in_pelvis`` — present in
    the upstream menagerie ``unitree_g1/scene_mjx.xml`` (and the MJX
    variants). It will not work against the stock ``g1.xml``, which
    only ships ``imu-pelvis-angular-velocity`` /
    ``imu-pelvis-linear-acceleration`` sensors.
    """

    def __init__(
        self,
        policy_path: str,
        default_angles: NDArray[Any],
        ctrl_dt: float,
        n_substeps: int,
        action_scale: float,
        twist: TwistCommand,
        drift_compensation: list[float] | None = None,
    ) -> None:
        super().__init__(
            policy_path,
            default_angles,
            n_substeps,
            action_scale,
            twist,
            ctrl_dt,
            drift_compensation,
        )

        # Two-foot bipedal gait phase, started 180° out of step.
        self._phase = np.array([0.0, np.pi])
        self._gait_freq = 1.5
        self._phase_dt = 2 * np.pi * self._gait_freq * ctrl_dt

    def get_obs(self, model: mujoco.MjModel, data: mujoco.MjData) -> NDArray[np.float32]:
        linvel = data.sensor("local_linvel_pelvis").data
        gyro = data.sensor("gyro_pelvis").data
        imu_xmat = data.site_xmat[model.site("imu_in_pelvis").id].reshape(3, 3)
        gravity = imu_xmat.T @ np.array([0, 0, -1])
        joint_angles = data.qpos[7:] - self._default_angles
        joint_velocities = data.qvel[6:]
        phase = np.concatenate([np.cos(self._phase), np.sin(self._phase)])
        command = self._twist.get_command()
        # Forward and lateral commands are policy-internally scaled 2×;
        # drift compensation pre-biases the command into the policy's
        # comfortable region (dimos's tested values for the bundled
        # weights).
        command[0] = command[0] * 2
        command[1] = command[1] * 2
        command[0] += self._drift_compensation[0]
        command[1] += self._drift_compensation[1]
        command[2] += self._drift_compensation[2]
        obs = np.hstack(
            [
                linvel,
                gyro,
                gravity,
                command,
                joint_angles,
                joint_velocities,
                self._last_action,
                phase,
            ]
        )
        return obs.astype(np.float32)

    def _post_control_update(self) -> None:
        phase_tp1 = self._phase + self._phase_dt
        self._phase = np.fmod(phase_tp1 + np.pi, 2 * np.pi) - np.pi


# Tested constants for the bundled bridge/configs/g1_policy.onnx
# weights. These were chosen by dimos's training run; the weights are
# tied to them. Do not change without retraining.
G1_ACTION_SCALE = 0.5
G1_DRIFT_COMPENSATION = [-0.18, 0.0, -0.09]
G1_CTRL_DT = 0.02
G1_SIM_DT = 0.002
G1_N_SUBSTEPS = round(G1_CTRL_DT / G1_SIM_DT)
