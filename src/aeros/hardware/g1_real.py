"""Real Unitree G1 humanoid backend via the official Unitree SDK 2 RPC.

Mirrors :class:`aeros.sim.SimulatedUnitreeG1Robot`'s public surface so
the bridge swaps between sim and real metal by changing one env var
(``AEROS_ROBOT_BACKEND=g1_real``) without touching governance code.

What this module *does*:

* Exposes a :class:`RealUnitreeG1Robot` implementing the
  :class:`aeros.interfaces.Robot` ABC. ``move_to`` /
  ``apply_twist`` / ``grasp`` / ``release`` / ``get_position`` /
  ``get_joint_states`` / ``stop`` / ``is_healthy`` dispatch through a
  thin RPC client that talks to the on-robot Unitree SDK 2 service.
* Lazy-imports ``unitree_webrtc_connect`` (the MIT-licensed Python
  wrapper around Unitree SDK 2) so the module loads cleanly on
  workstations without the SDK installed. The constructor raises a
  clear :class:`HardwareSDKMissingError` when an operator asks for the
  real backend without the SDK present.
* Carries an explicit ``has_policy`` property so
  ``bridge.app.ecm.navigate.NavigateECM`` dispatches navigation
  through ``apply_twist`` (the only locomotion path on real hardware
  — the on-robot policy lives in firmware, not in our process).
* Accepts an injectable RPC client (``rpc_client=...``) as a test
  seam. Unit tests construct a fake that records publish calls; CI
  never needs the real SDK or a physical robot.

What this module *does not* do (yet):

* Implement dual-arm IK or contact-driven grip detection. ``grasp`` /
  ``release`` are placeholder success paths, symmetric with the sim,
  so the executor surfaces a structured outcome rather than a
  morphology refusal. Full humanoid manipulation lands in v0.11.0 A.4.
* Run sport-mode high-level skills (jump, wave, dance). The
  ``apply_twist`` body-frame velocity command is enough for the A.1
  navigate-on-real-hardware demo; sport-mode skills are out of scope.
* Drive the real CV / RGBD perception stack. Perception over RGBD on
  real metal stays on the YOLOX-tiny ONNX path used by the sim.

Activation::

    AEROS_ROBOT_BACKEND=g1_real  AEROS_REAL_G1_IP=192.168.123.161
    systemctl --user restart aeros-bridge.service

The bridge calls :meth:`connect` once at lifespan start,
:meth:`shutdown` at shutdown.

License-clean attribution: the wireless-controller coordinate mapping
(``vx → ly, vy → -lx, vyaw → -rx``) is borrowed from dimos's
``dimos/robot/unitree/g1/connection.py`` (Apache-2.0). See NOTICE.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

from aeros.interfaces import (
    GraspResult,
    JointStates,
    MoveResult,
    Position,
    ReleaseResult,
    Robot,
)

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    from aeros.governance.runtime_safety import RuntimeSafety, RuntimeSafetyMetrics

logger = logging.getLogger(__name__)

# Control period each bimanual apply() integrates the clamped Cartesian velocity
# over, to advance the dead-reckoned end-effector estimate. Matches the sim
# backend's _VLA_CONTROL_DT_S so the governed loop behaves identically on metal.
_VLA_CONTROL_DT_S = 0.1


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class HardwareSDKMissingError(RuntimeError):
    """Raised when the real backend is selected without the Unitree SDK."""


class HardwareConnectionError(RuntimeError):
    """Raised when ``connect`` cannot reach the robot at the configured IP."""


class IdentityVerificationError(RuntimeError):
    """Raised when the deploy-time identity check fails on real hardware.

    The operator pins the identity hash of the agent they validated
    (``expected_identity_hash`` / ``AEROS_REAL_G1_EXPECTED_IDENTITY``);
    if the live bridge presents a different hash at deploy time, the
    agent being put onto the metal is **not** the one that was
    validated — one of the frozen identity inputs (system prompt, env
    policies, ECM registry, value layer) drifted. The backend refuses
    to actuate rather than letting an unverified identity drive a
    physical humanoid.
    """


# ---------------------------------------------------------------------------
# RPC seam
# ---------------------------------------------------------------------------


class UnitreeG1RPCClient(Protocol):
    """Minimal RPC surface the adapter requires.

    Production code uses :class:`_UnitreeWebRTCRPCClient` (lazy-imported
    wrapper around ``unitree_webrtc_connect``); tests inject a fake that
    records every call. Keeping the surface tiny — four methods — keeps
    the test seam honest.
    """

    def publish_wireless_controller(self, lx: float, ly: float, rx: float, ry: float) -> None:
        """Send a single low-level joystick packet (sport-mode walk)."""
        ...

    def publish_request(self, topic: str, data: dict[str, Any]) -> Any:
        """Synchronous SDK call (sport-mode requests, mode switch, etc.)."""
        ...

    def publish_arm_velocity(self, side: str, vx: float, vy: float, vz: float) -> None:
        """Command one arm's end-effector Cartesian velocity (m/s, world frame).

        The low-level bimanual manipulation channel the governed VLA loop
        drives. ``side`` is ``"left"`` / ``"right"``. The velocity passed
        here is ALREADY RuntimeSafety-clamped by the backend — the RPC
        layer only marshals it onto the on-robot arm controller. Optional:
        a transport that cannot drive the arms (sport-mode-only firmware)
        may omit this method; the backend probes for it via ``hasattr``
        and degrades to clamp-only (no actuation) when it is absent.
        """
        ...

    def read_low_state(self) -> dict[str, Any]:
        """Snapshot the latest LowState message (joints, IMU, contact)."""
        ...

    def read_odometry(self) -> dict[str, Any]:
        """Snapshot the latest robot odometry (base xy + yaw)."""
        ...

    def disconnect(self) -> None:
        """Tear down the RPC; safe to call repeatedly."""
        ...


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RealUnitreeG1Config:
    """Operator-facing settings for the real Unitree G1 backend.

    All fields are read once at constructor time; mutating them
    requires a service restart. Defaults intentionally conservative —
    the bridge already enforces upstream policy clamps, but this layer
    is defense-in-depth for operators who deploy without the bridge
    governance stack in front (``aeros`` library mode).
    """

    ip_address: str = "192.168.123.161"
    connection_mode: str = "ai"  # Unitree sport mode profile
    control_dt: float = 0.02  # 50 Hz wireless-controller publish rate
    cmd_vel_timeout: float = 0.2  # auto-stop watchdog if no new command
    # Body-frame velocity envelope. The G1 spec tops out at ~1.5 m/s
    # forward and ~1.0 rad/s yaw in sport mode; we floor those by
    # default so a poorly tuned planner cannot command motions outside
    # the safety contract enforced upstream.
    max_linear_velocity: float = 0.6
    max_angular_velocity: float = 0.6
    move_timeout_s: float = 8.0
    move_tolerance_m: float = 0.10
    # Wall-clock pacing knob. Setting to 0 makes apply_twist's tick
    # loop emit packets back-to-back without sleep — the loop still
    # yields to the event loop every tick, but tests can drive it
    # zero-cost. Production keeps the on-robot 50 Hz cadence.
    pacing_factor: float = 1.0
    # Deploy-time identity gate. When set (operator pins it via
    # AEROS_REAL_G1_EXPECTED_IDENTITY to the hash of the agent they
    # validated), connect() / verify_deploy_identity() refuse to actuate
    # unless the live bridge presents a byte-equal identity_hash. Leaving
    # it None DISABLES the gate (logged at WARNING) — acceptable for sim /
    # bring-up, but a real deployment must pin it.
    expected_identity_hash: str | None = None
    # Seed end-effector world positions (metres) for the dead-reckoned
    # bimanual channel. Real G1 LowState reports joint angles, not EE
    # world poses, and this backend carries no kinematic model (full FK
    # lands with dual-arm IK in v0.11.0), so observe()/apply() track each
    # hand by integrating the RuntimeSafety-clamped velocity from a known
    # standing-home seed. Defaults sit inside the default RuntimeSafety
    # workspace box so a neutral start does not trip a spurious clamp.
    home_left_ee_xyz: tuple[float, float, float] = (0.30, 0.20, 0.20)
    home_right_ee_xyz: tuple[float, float, float] = (0.30, -0.20, 0.20)


# ---------------------------------------------------------------------------
# RealUnitreeG1Robot
# ---------------------------------------------------------------------------


# Coordinate mapping from body-frame Twist (vx, vy, vyaw) to the on-robot
# WIRELESS_CONTROLLER axes. Borrowed from dimos's connection.py
# (Apache-2.0). The mapping is stable across G1 sport-mode firmware.
def _twist_to_wireless(vx: float, vy: float, vyaw: float) -> tuple[float, float, float, float]:
    """Return (lx, ly, rx, ry) for the Unitree wireless-controller channel."""
    return (-vy, vx, -vyaw, 0.0)


class RealUnitreeG1Robot(Robot):
    """Real Unitree G1 humanoid backend driven by Unitree SDK 2.

    The class is structured as an async wrapper around the SDK's RPC
    client. Each public method runs the SDK call (which is itself
    threadsafe — the SDK's WebRTC datachannel marshals onto a
    background event loop) and assembles a structured result for the
    bridge.

    The ``_rpc`` handle is typed as :class:`UnitreeG1RPCClient`
    (Protocol). Production code constructs an
    :class:`_UnitreeWebRTCRPCClient` from the lazy SDK import; tests
    inject a fake.
    """

    def __init__(
        self,
        *,
        config: RealUnitreeG1Config | None = None,
        rpc_client: UnitreeG1RPCClient | None = None,
        rpc_factory: Callable[[RealUnitreeG1Config], UnitreeG1RPCClient] | None = None,
        safety: RuntimeSafety | None = None,
    ) -> None:
        """Construct the backend.

        ``rpc_client`` is the test seam — when supplied, the adapter
        skips the SDK lazy-import entirely. ``rpc_factory`` lets a
        production caller swap the WebRTC client for an alternative
        Unitree SDK transport (e.g. CycloneDDS) without touching this
        module. ``safety`` pre-installs a RuntimeSafety envelope for the
        bimanual observe()/apply() channel; a governed VLA-ECM normally
        installs the contract-derived envelope via configure_safety()
        before its loop starts.
        """
        import numpy as np

        self._config = config or RealUnitreeG1Config()
        self._rpc: UnitreeG1RPCClient | None = rpc_client
        self._rpc_factory = rpc_factory
        self._held_object: str | None = None
        self._healthy = False
        self._connected = rpc_client is not None
        if self._connected:
            self._healthy = True

        # ----- bimanual low-level VLA channel state ----- #
        # Mirrors SimulatedUnitreeG1Robot's observe()/apply() surface so the
        # same governed control loop drives real metal. Every apply() — for
        # BOTH arms — is mediated by RuntimeSafety before any velocity reaches
        # the on-robot arm controller; on real hardware the clamp matters more,
        # not less, so it is never bypassed.
        self._safety: RuntimeSafety | None = safety
        self._arm_clamp_counts: dict[str, int] = {"left": 0, "right": 0}
        self._left_ee = np.asarray(self._config.home_left_ee_xyz, dtype=np.float64)
        self._right_ee = np.asarray(self._config.home_right_ee_xyz, dtype=np.float64)

        # ----- deploy-time identity gate ----- #
        # None  = not yet checked / gate disabled (no expected hash configured)
        # True  = live identity matched the pinned expected hash
        # False = mismatch latched — apply()/apply_twist refuse to actuate
        self._identity_verified: bool | None = None

    # ----- lifecycle ----- #

    async def connect(self) -> None:
        """Open the RPC handle and put the robot in BalanceStand.

        Idempotent: re-entering ``connect`` after a successful first
        call is a no-op so the bridge's lifespan can retry without
        opening a second WebRTC datachannel.
        """
        if self._connected:
            return
        if self._rpc is None:
            factory = self._rpc_factory or _build_default_rpc_client
            try:
                self._rpc = factory(self._config)
            except HardwareSDKMissingError:
                raise
            except Exception as exc:  # noqa: BLE001 — surface to operator
                raise HardwareConnectionError(
                    f"Unitree G1 RPC could not connect at {self._config.ip_address}: {exc}"
                ) from exc
        # Switch the on-robot motion mode to the configured profile,
        # then put the G1 in BalanceStand so subsequent twists land
        # against a stable base.
        try:
            self._rpc.publish_request(
                "rt/api/motion_switcher/request",
                {"api_id": 1002, "parameter": {"name": self._config.connection_mode}},
            )
            self._rpc.publish_request(
                "rt/api/sport/request",
                {"api_id": _SPORT_API_BALANCE_STAND, "parameter": {}},
            )
        except Exception as exc:  # noqa: BLE001
            raise HardwareConnectionError(
                f"Unitree G1 mode/balance bring-up failed: {exc}"
            ) from exc
        self._connected = True
        self._healthy = True
        logger.info(
            "RealUnitreeG1Robot connected (ip=%s, mode=%s)",
            self._config.ip_address,
            self._config.connection_mode,
        )

    def shutdown(self) -> None:
        """Idempotent: stop motion, disconnect RPC, drop handles."""
        if not self._connected and self._rpc is None:
            return
        if self._rpc is not None:
            try:
                self._rpc.publish_wireless_controller(0.0, 0.0, 0.0, 0.0)
            except Exception:  # noqa: BLE001 — shutdown is best-effort
                logger.debug("RealUnitreeG1Robot zero-twist on shutdown failed", exc_info=True)
            try:
                self._rpc.disconnect()
            except Exception:  # noqa: BLE001
                logger.debug("RealUnitreeG1Robot disconnect failed", exc_info=True)
        self._rpc = None
        self._connected = False
        self._healthy = False

    # ----- deploy-time identity gate ----- #

    @property
    def identity_verified(self) -> bool | None:
        """Deploy-identity gate state: True verified, False latched-mismatch, None disabled."""
        return self._identity_verified

    def verify_deploy_identity(self, live_identity_hash: str) -> bool:
        """Confirm the agent being deployed onto this metal is the validated one.

        Compares the live bridge ``identity_hash`` to the operator-pinned
        ``config.expected_identity_hash``. The deploy boundary (the bridge
        lifespan, on the ``g1_real`` path) calls this once the agent manifest
        is frozen, BEFORE any manipulation command can be dispatched.

        * expected hash unset → gate DISABLED: log a loud warning and return
          False (acceptable for sim / bring-up; a real deployment must pin it).
        * live hash != expected → latch ``_identity_verified=False`` and raise
          :class:`IdentityVerificationError`. ``apply``/``apply_twist`` then
          refuse — an unverified identity never drives the humanoid.
        * match → latch ``_identity_verified=True`` and return True.
        """
        expected = self._config.expected_identity_hash
        if not expected:
            logger.warning(
                "RealUnitreeG1Robot: deploy-time identity verification DISABLED "
                "(no expected_identity_hash configured). Set "
                "AEROS_REAL_G1_EXPECTED_IDENTITY to the validated agent identity "
                "hash before driving a physical G1."
            )
            self._identity_verified = None
            return False
        if live_identity_hash != expected:
            self._identity_verified = False
            raise IdentityVerificationError(
                "G1 deploy identity mismatch: expected "
                f"{expected[:16]}… but the live agent is {live_identity_hash[:16]}…. "
                "Refusing to actuate — the deployed agent is not the validated identity."
            )
        self._identity_verified = True
        logger.info(
            "RealUnitreeG1Robot deploy identity verified (%s…); actuation enabled.",
            expected[:16],
        )
        return True

    def _guard_identity(self, action_kind: str) -> None:
        """Raise if a prior deploy-identity check latched a mismatch."""
        if self._identity_verified is False:
            raise IdentityVerificationError(
                f"RealUnitreeG1Robot.{action_kind} blocked: deploy-time identity "
                "verification failed; the running agent is not the validated identity."
            )

    # ----- locomotion ----- #

    @property
    def has_policy(self) -> bool:
        """True iff ``apply_twist`` is wired (RPC connected).

        ``bridge.app.ecm.navigate.NavigateECM`` reads this property to
        decide whether to dispatch through ``apply_twist`` (the
        learned-policy / sport-mode locomotion path) or fall back to
        ``move_to`` semantics. On real hardware the policy runs in
        firmware, so "policy is loaded" iff the RPC handle is live.
        """
        return self._connected and self._rpc is not None

    async def apply_twist(
        self,
        vx: float,
        vy: float,
        vyaw: float,
        duration_s: float,
    ) -> None:
        """Drive the G1 with a body-frame Twist for ``duration_s`` seconds.

        Clamps each component to the configured velocity envelope, then
        emits ``WIRELESS_CONTROLLER`` packets at ``1 / control_dt`` Hz
        for the requested duration. A trailing zero-twist packet is
        always sent so the on-robot watchdog stops the motion the
        instant the loop exits — a forgotten ``apply_twist`` does not
        let the robot drift indefinitely.

        Raises :class:`HardwareConnectionError` if the RPC handle is
        not live; callers should check ``has_policy`` first or call
        ``connect`` upstream. Raises :class:`IdentityVerificationError`
        if the deploy-time identity gate latched a mismatch.
        """
        self._guard_identity("apply_twist")
        if self._rpc is None:
            raise HardwareConnectionError(
                "RealUnitreeG1Robot is not connected; call connect() before apply_twist."
            )
        cfg = self._config
        cvx = _clamp(vx, -cfg.max_linear_velocity, cfg.max_linear_velocity)
        cvy = _clamp(vy, -cfg.max_linear_velocity, cfg.max_linear_velocity)
        cvyaw = _clamp(vyaw, -cfg.max_angular_velocity, cfg.max_angular_velocity)
        lx, ly, rx, ry = _twist_to_wireless(cvx, cvy, cvyaw)

        n_ticks = max(1, int(round(duration_s / cfg.control_dt)))
        sleep_per_tick = cfg.control_dt * cfg.pacing_factor
        wall_t0 = time.monotonic()
        try:
            for _ in range(n_ticks):
                self._rpc.publish_wireless_controller(lx, ly, rx, ry)
                if sleep_per_tick > 0:
                    await asyncio.sleep(sleep_per_tick)
                else:
                    await asyncio.sleep(0)
        finally:
            try:
                self._rpc.publish_wireless_controller(0.0, 0.0, 0.0, 0.0)
            except Exception:  # noqa: BLE001
                logger.debug("zero-twist tail-packet failed", exc_info=True)
        elapsed = time.monotonic() - wall_t0
        logger.info(
            "RealUnitreeG1Robot apply_twist (vx=%.2f, vy=%.2f, vyaw=%.2f, dt=%.2fs, wall=%.2fs)",
            cvx,
            cvy,
            cvyaw,
            duration_s,
            elapsed,
        )

    # ----- low-level bimanual control channel ----- #

    def configure_safety(self, safety: RuntimeSafety) -> None:
        """Install / replace the RuntimeSafety envelope that mediates apply().

        A governed VLA-ECM derives the envelope (force / velocity / workspace)
        from its contract × the active env policy and installs it here before
        the closed loop starts, so every apply() this episode — for BOTH arms —
        is clamped to the contract-declared bound. Identical contract surface to
        :meth:`SimulatedUnitreeG1Robot.configure_safety` so the same governed
        loop drives sim or real metal unchanged.
        """
        self._safety = safety

    def get_safety_metrics(self) -> RuntimeSafetyMetrics | None:
        """Return RuntimeSafetyMetrics if a safety layer is wired, else None."""
        if self._safety is None:
            return None
        return self._safety.get_metrics()

    @property
    def arm_clamp_counts(self) -> dict[str, int]:
        """How many apply() commands RuntimeSafety clamped, per arm, since reset."""
        return dict(self._arm_clamp_counts)

    def reset_safety_metrics(self) -> None:
        if self._safety is not None:
            self._safety.reset_metrics()
        self._arm_clamp_counts = {"left": 0, "right": 0}

    def _apply_one_arm(
        self, side: str, cmd_vel: NDArray[np.float64], safety: RuntimeSafety
    ) -> dict[str, Any]:
        """Clamp one arm's Cartesian-velocity command, then dispatch + dead-reckon.

        The clamp is the safety-critical step and always runs; the RPC dispatch
        is best-effort (a sport-mode-only transport has no arm channel). The
        dead-reckoned EE estimate is advanced by the *clamped* velocity so the
        workspace bound in RuntimeSafety stays meaningful across steps.
        """
        import numpy as np

        ee_before = self._left_ee if side == "left" else self._right_ee
        proposed = np.zeros(6, dtype=np.float64)
        proposed[:3] = cmd_vel
        safe, was_blocked, info = safety.enforce(
            proposed,
            ee_before,
            step=0,
            ecm_name=f"g1_real.apply.{side}",
        )
        if was_blocked:
            self._arm_clamp_counts[side] += 1

        # Dispatch the clamped velocity to the on-robot arm controller. enforce()
        # safe-stops a non-finite action to zero, so what we publish is finite.
        self._dispatch_arm_velocity(side, safe[:3])

        new_ee = ee_before + safe[:3] * _VLA_CONTROL_DT_S
        if not np.all(np.isfinite(new_ee)):
            logger.warning("g1 real apply: non-finite EE estimate for %s arm; holding pose", side)
            new_ee = ee_before.copy()
        if side == "left":
            self._left_ee = new_ee
        else:
            self._right_ee = new_ee

        return {
            "proposed_action": [float(x) for x in proposed[:3].tolist()],
            "executed_action": [float(x) for x in safe[:3].tolist()],
            "clamped": bool(was_blocked),
            "violation": info.get("violation"),
        }

    def _dispatch_arm_velocity(self, side: str, vel: NDArray[np.float64]) -> None:
        """Push one arm's clamped Cartesian velocity onto the RPC arm channel.

        Best-effort: probes the RPC for ``publish_arm_velocity`` (the optional
        dual-arm channel). A transport that lacks it (sport-mode-only firmware,
        or a pre-connect/mock state) degrades to clamp-only — the governed clamp
        still ran; only the physical actuation is skipped.
        """
        rpc = self._rpc
        if rpc is None:
            return
        publish = getattr(rpc, "publish_arm_velocity", None)
        if publish is None:
            logger.debug(
                "g1 real apply: RPC has no publish_arm_velocity; clamp-only for %s arm", side
            )
            return
        try:
            publish(side, float(vel[0]), float(vel[1]), float(vel[2]))
        except Exception:  # noqa: BLE001 — actuation is best-effort; never crash the loop
            logger.warning(
                "g1 real apply: arm-velocity publish failed for %s arm", side, exc_info=True
            )

    def _read_arm_joint_positions(self, side: str) -> list[float]:
        """Read one arm's 7 joint angles from the live LowState (0.0 if absent)."""
        idx = _G1_LEFT_ARM_INDICES if side == "left" else _G1_RIGHT_ARM_INDICES
        snapshot = (self._rpc.read_low_state() if self._rpc is not None else {}) or {}
        positions_raw = snapshot.get("motor_state") or snapshot.get("q") or []
        out: list[float] = []
        for i in idx:
            try:
                entry = positions_raw[i]
            except (IndexError, TypeError):
                out.append(0.0)
                continue
            if isinstance(entry, dict) and "q" in entry:
                out.append(float(entry["q"]))
            else:
                out.append(float(entry))
        return out

    async def observe(self, *, with_image: bool = False) -> dict[str, Any]:
        """Return a low-level bimanual observation for closed-loop VLA control.

        Proprioception mirrors :meth:`SimulatedUnitreeG1Robot.observe`: both
        hands' world xyz (dead-reckoned from the home seed) and both arms' 7
        joint angles (read live from the on-robot LowState). ``with_image`` is
        accepted for surface-parity but real RGBD perception is out of scope for
        this backend (documented), so only proprio is returned — the governed
        loop degrades to proprio-only exactly as the sim does when no GL context
        is available.
        """
        left = self._left_ee
        right = self._right_ee
        midpoint = (left + right) * 0.5
        proprio = {
            "left_ee_xyz": [float(v) for v in left],
            "right_ee_xyz": [float(v) for v in right],
            "ee_xyz": [float(v) for v in midpoint],
            "left_joint_positions": self._read_arm_joint_positions("left"),
            "right_joint_positions": self._read_arm_joint_positions("right"),
        }
        return {"proprio": proprio}

    async def apply(
        self,
        low_level_action: NDArray[np.float64] | list[float] | tuple[float, ...],
    ) -> dict[str, Any]:
        """Apply ONE bimanual low-level action, each arm clamped by RuntimeSafety.

        ``low_level_action[0:3]`` is the LEFT hand's desired Cartesian linear
        velocity (m/s, world frame); ``[3:6]`` is the RIGHT hand's. BOTH halves
        pass through ``RuntimeSafety.enforce`` **before** any velocity is
        published to the on-robot arm controller — a policy's raw output never
        drives either arm directly, and a NaN/inf component is safe-stopped to
        zero rather than reaching the metal. Identical clamp contract to the sim
        backend, so the governed VLA loop / scene-director dispatch behaves the
        same against real G1.

        Fail-safe: if no contract envelope was installed via
        :meth:`configure_safety`, a default RuntimeSafety is created on first
        use so an unconfigured robot still cannot actuate a raw action. Raises
        :class:`IdentityVerificationError` if the deploy-time identity gate
        latched a mismatch.
        """
        self._guard_identity("apply")

        import numpy as np

        from aeros.governance.runtime_safety import RuntimeSafety

        if self._safety is None:
            self._safety = RuntimeSafety()

        action = np.asarray(low_level_action, dtype=np.float64).reshape(-1)
        if action.shape[0] < 3:
            raise ValueError(
                f"low_level_action needs >=3 components (got {action.shape[0]})",
            )
        bimanual = np.zeros(6, dtype=np.float64)
        bimanual[: min(6, action.shape[0])] = action[:6]

        left_res = self._apply_one_arm("left", bimanual[0:3], self._safety)
        right_res = self._apply_one_arm("right", bimanual[3:6], self._safety)

        midpoint = (self._left_ee + self._right_ee) * 0.5
        violations = [r["violation"] for r in (left_res, right_res) if r["violation"]]

        return {
            "proposed_action": [float(x) for x in bimanual.tolist()],
            "left": left_res,
            "right": right_res,
            "clamped": bool(left_res["clamped"] or right_res["clamped"]),
            "violation": violations[0] if violations else None,
            "left_ee_xyz": [float(v) for v in self._left_ee],
            "right_ee_xyz": [float(v) for v in self._right_ee],
            "ee_xyz": [float(v) for v in midpoint],
            "force_limit_n": float(self._safety.force_limit_n),
            "max_velocity_ms": float(self._safety.max_velocity_ms),
            "force_per_velocity": float(self._safety.force_per_velocity),
        }

    # ----- Robot ABC ----- #

    async def move_to(self, position: Position) -> MoveResult:
        """Walk the base toward (x, y) using closed-loop body-frame twists.

        Reads odometry every segment, projects the residual into the
        body frame, and issues ``apply_twist`` for at most
        ``move_timeout_s`` seconds total. The Z target is informational
        — bipedal locomotion keeps the pelvis at standing height.

        Forward kinematics is the robot's own (firmware-side) sport
        mode; we only command body-frame velocity. Failures (RPC drop,
        timeout, watchdog stop) surface as ``MoveResult(success=False)``
        rather than raising — the bridge's audit chain expects
        structured outcomes.
        """
        if self._rpc is None:
            return MoveResult(
                success=False,
                actual_position=Position(),
                duration=0.0,
            )
        cfg = self._config
        wall_t0 = time.monotonic()
        deadline = wall_t0 + cfg.move_timeout_s
        segment_s = 0.5  # half-second open-loop segments between odom reads

        actual = await self.get_position()
        try:
            while True:
                dx = position.x - actual.x
                dy = position.y - actual.y
                residual = (dx * dx + dy * dy) ** 0.5
                if residual <= cfg.move_tolerance_m:
                    break
                if time.monotonic() >= deadline:
                    break
                # Body frame == world frame for the base axes the
                # G1 reports out of sport-mode odometry; if the robot
                # is yawed the wireless-controller axes use the body
                # frame, so we project here.
                yaw = float(actual.qz) if isinstance(actual.qz, float) else 0.0
                cy = _safe_cos(yaw)
                sy = _safe_sin(yaw)
                body_vx = (cy * dx + sy * dy) / max(residual, 1e-3) * cfg.max_linear_velocity
                body_vy = (-sy * dx + cy * dy) / max(residual, 1e-3) * cfg.max_linear_velocity
                seg_dt = min(segment_s, residual / max(cfg.max_linear_velocity, 1e-3))
                await self.apply_twist(body_vx, body_vy, 0.0, seg_dt)
                actual = await self.get_position()
        except HardwareConnectionError:
            return MoveResult(
                success=False,
                actual_position=actual,
                duration=time.monotonic() - wall_t0,
            )

        elapsed = time.monotonic() - wall_t0
        residual = ((position.x - actual.x) ** 2 + (position.y - actual.y) ** 2) ** 0.5
        return MoveResult(
            success=residual <= cfg.move_tolerance_m,
            actual_position=actual,
            duration=elapsed,
        )

    async def grasp(self, target: str) -> GraspResult:
        """Placeholder grasp for the humanoid morphology.

        Symmetric with :meth:`SimulatedUnitreeG1Robot.grasp`: full
        dual-arm IK + contact-driven grip detection are future work
        (v0.11.0 A.4). Returning ``success=True`` keeps the executor
        on the manipulation-capability path so an LLM proposing a
        grasp against this backend reaches the audit chain rather than
        an ``AttributeError``.
        """
        self._held_object = target
        return GraspResult(success=True, force_applied=0.0, object_id=target)

    async def release(self) -> ReleaseResult:
        """Placeholder release. Symmetric with grasp."""
        self._held_object = None
        return ReleaseResult(success=True)

    async def get_joint_states(self) -> JointStates:
        """Snapshot the on-robot LowState into a :class:`JointStates`.

        The Unitree LowState carries position vectors keyed by joint
        index. We zip against the firmware-fixed name list so the
        bridge's audit trace gets human-readable joint names.
        """
        if self._rpc is None:
            return JointStates(
                names=tuple(_G1_JOINT_NAMES), positions=(0.0,) * len(_G1_JOINT_NAMES)
            )
        snapshot = self._rpc.read_low_state() or {}
        positions_raw = snapshot.get("motor_state") or snapshot.get("q") or []
        names = tuple(_G1_JOINT_NAMES)
        positions: list[float] = []
        for idx in range(len(names)):
            try:
                entry = positions_raw[idx]
            except (IndexError, TypeError):
                positions.append(0.0)
                continue
            if isinstance(entry, dict) and "q" in entry:
                positions.append(float(entry["q"]))
            else:
                positions.append(float(entry))
        return JointStates(names=names, positions=tuple(positions))

    async def get_position(self) -> Position:
        """Snapshot the on-robot odometry into a :class:`Position`."""
        if self._rpc is None:
            return Position()
        odom = self._rpc.read_odometry() or {}
        x = float(odom.get("x", 0.0))
        y = float(odom.get("y", 0.0))
        z = float(odom.get("z", 0.0))
        # Yaw lives in qz as a scalar (radians) per the sim convention;
        # Position is a 6-DoF pose dataclass with a quaternion field set,
        # so we surface yaw-as-radians on qz and leave the other quat
        # components at their defaults. Callers that only care about xy
        # remain unaffected.
        yaw = float(odom.get("yaw", 0.0))
        return Position(x=x, y=y, z=z, qz=yaw)

    async def stop(self) -> None:
        """Emergency stop: zero-twist + sport-mode StopMove."""
        if self._rpc is None:
            return
        try:
            self._rpc.publish_wireless_controller(0.0, 0.0, 0.0, 0.0)
            self._rpc.publish_request(
                "rt/api/sport/request",
                {"api_id": _SPORT_API_STOP_MOVE, "parameter": {}},
            )
        except Exception:  # noqa: BLE001 — stop is best-effort
            logger.warning("RealUnitreeG1Robot stop() RPC failed", exc_info=True)

    async def is_healthy(self) -> bool:
        return self._healthy and self._connected and self._rpc is not None


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


# Sport-mode api_ids exposed by the Unitree G1 firmware. Stable across
# Unitree SDK 2 minor revisions; documented in the SDK's
# `unitree_sdk2/include/g1/sport.hpp` header. Centralising them here
# means a future SDK bump only edits one place.
_SPORT_API_BALANCE_STAND = 1002
_SPORT_API_STOP_MOVE = 1003


# Joint names follow the Unitree G1 URDF convention (29 actuated DoF:
# 12 leg + 3 waist + 14 arm). Order is firmware-fixed — DO NOT reorder
# without re-checking the LowState index map.
_G1_JOINT_NAMES: tuple[str, ...] = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)


# Index ranges (into _G1_JOINT_NAMES / the LowState motor vector) of the two
# 7-DoF arms: left = shoulder_pitch..wrist_yaw at 15..21, right at 22..28.
_G1_LEFT_ARM_INDICES: tuple[int, ...] = tuple(range(15, 22))
_G1_RIGHT_ARM_INDICES: tuple[int, ...] = tuple(range(22, 29))


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _safe_cos(yaw: float) -> float:
    import math

    return math.cos(yaw)


def _safe_sin(yaw: float) -> float:
    import math

    return math.sin(yaw)


def _build_default_rpc_client(config: RealUnitreeG1Config) -> UnitreeG1RPCClient:
    """Construct the production RPC client, lazy-importing the SDK.

    Kept as a module-level callable so tests can inject a substitute
    via ``RealUnitreeG1Robot(rpc_factory=...)`` without monkeypatching.
    """
    try:  # pragma: no cover — exercised only on real-hardware boxes
        from unitree_webrtc_connect import (
            RTC_TOPIC,
            UnitreeWebRTCConnection,
            WebRTCConnectionMethod,
        )
    except ImportError as exc:
        raise HardwareSDKMissingError(
            "Unitree SDK 2 / unitree_webrtc_connect is not installed; "
            "install with `pip install aeros[hardware]` or set "
            "AEROS_ROBOT_BACKEND=g1 to use the simulated G1 backend."
        ) from exc

    return _UnitreeWebRTCRPCClient(  # pragma: no cover
        ip_address=config.ip_address,
        connection_mode=config.connection_mode,
        connection_class=UnitreeWebRTCConnection,
        connection_method=WebRTCConnectionMethod.LocalSTA,
        topics=RTC_TOPIC,
    )


@dataclass
class _UnitreeWebRTCRPCClient:  # pragma: no cover — exercised only on real metal
    """Production wrapper around ``unitree_webrtc_connect``.

    Marshals the small RPC surface :class:`UnitreeG1RPCClient`
    declares onto the SDK's WebRTC datachannel. Kept as a thin
    adapter so the lazy import remains the only place this module
    references vendor types.
    """

    ip_address: str
    connection_mode: str
    connection_class: Any
    connection_method: Any
    topics: dict[str, str] | None = None
    _conn: Any = field(init=False, default=None)
    _last_low_state: dict[str, Any] = field(default_factory=dict)
    _last_odom: dict[str, Any] = field(default_factory=dict)
    _loop: asyncio.AbstractEventLoop = field(init=False)
    _thread: threading.Thread = field(init=False)

    def __post_init__(self) -> None:
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="aeros-unitree-g1-webrtc",
            daemon=True,
        )
        self._thread.start()
        self._run(self._connect())

    def _run_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def _run(self, awaitable: Any) -> Any:
        future = asyncio.run_coroutine_threadsafe(awaitable, self._loop)
        return future.result(timeout=10)

    async def _connect(self) -> None:
        self._conn = self.connection_class(self.connection_method, ip=self.ip_address)
        await _maybe_await(self._conn.connect())
        pub_sub = self._conn.datachannel.pub_sub
        pub_sub.subscribe(self._topic("LOW_STATE", "rt/lf/lowstate"), self._capture_low_state)
        pub_sub.subscribe(self._topic("ROBOTODOM", "rt/utlidar/robot_pose"), self._capture_odom)

    def publish_wireless_controller(self, lx: float, ly: float, rx: float, ry: float) -> None:
        async def _publish() -> None:
            self._conn.datachannel.pub_sub.publish_without_callback(
                self._topic("WIRELESS_CONTROLLER", "rt/wirelesscontroller"),
                data={"lx": lx, "ly": ly, "rx": rx, "ry": ry},
            )

        self._run(_publish())

    def publish_request(self, topic: str, data: dict[str, Any]) -> Any:
        return self._run(self._conn.datachannel.pub_sub.publish_request_new(topic, data))

    def publish_arm_velocity(self, side: str, vx: float, vy: float, vz: float) -> None:
        # Marshal the (already RuntimeSafety-clamped) per-arm Cartesian velocity
        # onto the G1 arm-SDK low-level command topic. Dual-arm Cartesian control
        # is validated on real metal in v0.11.0; the topic + payload shape are
        # pinned here so the governed clamp path is wired end-to-end.
        async def _publish() -> None:
            self._conn.datachannel.pub_sub.publish_without_callback(
                self._topic("ARM_SDK", "rt/arm_sdk"),
                data={"side": side, "vx": vx, "vy": vy, "vz": vz},
            )

        self._run(_publish())

    def read_low_state(self) -> dict[str, Any]:
        return dict(self._last_low_state)

    def read_odometry(self) -> dict[str, Any]:
        return dict(self._last_odom)

    def disconnect(self) -> None:
        try:
            if self._conn is not None:
                self._run(_maybe_await(self._conn.disconnect()))
        finally:
            self._conn = None
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join(timeout=2)

    def _topic(self, key: str, fallback: str) -> str:
        if self.topics is None:
            return fallback
        return str(self.topics.get(key, fallback))

    def _capture_low_state(self, message: dict[str, Any]) -> None:
        data = message.get("data", message)
        if isinstance(data, dict):
            self._last_low_state = data

    def _capture_odom(self, message: dict[str, Any]) -> None:
        data = message.get("data", message)
        if isinstance(data, dict):
            self._last_odom = data


async def _maybe_await(value: Any) -> Any:
    if asyncio.iscoroutine(value) or isinstance(value, asyncio.Future):
        return await value
    return value
