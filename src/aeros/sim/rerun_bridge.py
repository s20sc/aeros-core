"""Rerun bridge for the AEROS sim layer.

Pushes MuJoCo state to a Rerun viewer (web at http://localhost:9090 by default
when `mode='web'`) so the operator can watch the robot move while the LLM
issues governance-checked commands. Modeled after dimos's
`visualization/rerun/bridge.py` but simplified to call from the same process
as the AEROS bridge for the 4a MVP.

Logged hierarchy under the `world/` entity tree:

    world/robot/<body_name>          Transform3D for each MuJoCo body
    world/target                     Points3D markers for IK targets
    world/forces/<contact_id>        Arrows3D for contact forces (later)

Time is set via `rr.set_time(seconds=...)` using `MuJoCoRuntime.read_state().time`,
so timeline scrubbing in the viewer matches sim time.

Usage::

    bridge = RerunBridge.start("aeros-sim", mode="web")
    bridge.log_static_geometry(rt)         # one-time on robot load
    while running:
        bridge.log_state(rt)               # each step or at viz Hz
"""

from __future__ import annotations

import logging
import os
import queue
import signal
import sys
import threading
import time
from contextlib import suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from aeros.sim.mujoco_runtime import MuJoCoRuntime

logger = logging.getLogger(__name__)
_SERVER_START_TIMEOUT_S = 10.0
# rerun's `rr.spawn()` (mode="spawn") launches a detached
# `rerun --serve-web` subprocess that survives the parent. systemd's
# `KillMode=control-group` does not always reach it. We explicitly
# SIGTERM tracked PIDs on shutdown; SIGKILL after this grace window.
# Tuned below 5s to satisfy the bridge-down acceptance budget.
_RERUN_SHUTDOWN_GRACE_S = 3.0


ViewerMode = Literal["web", "spawn", "connect", "none"]


def _read_comm(pid: int) -> str | None:
    """Return `/proc/<pid>/comm` stripped, or None if unreadable.

    Callers use the captured value to detect PID reuse — if a
    later read does not match the value captured at spawn, the original
    process has exited and a different one now owns the PID.
    """
    if not sys.platform.startswith("linux"):
        return None
    try:
        with open(f"/proc/{pid}/comm") as fh:
            return fh.read().strip()
    except OSError:
        return None


def _list_rerun_pids() -> set[int]:
    """Linux-only: PIDs whose `comm` is `rerun`.

    rerun-sdk's spawn path execs the bundled `rerun_cli/rerun` binary,
    whose `/proc/<pid>/comm` is exactly "rerun". Diffing this set
    before and after `_activate` isolates the subprocess we just spawned
    without depending on the SDK exposing a PID handle.
    """
    if not sys.platform.startswith("linux"):
        return set()
    pids: set[int] = set()
    try:
        entries = os.listdir("/proc")
    except OSError:
        return pids
    for entry in entries:
        if not entry.isdigit():
            continue
        if _read_comm(int(entry)) == "rerun":
            pids.add(int(entry))
    return pids


@dataclass(frozen=True)
class _TrackedPid:
    """A rerun child PID together with its `/proc/<pid>/comm` at spawn.

    PIDs are reused. Before signalling at shutdown we re-read
    /proc/<pid>/comm and only deliver the signal if the live value
    still matches the value captured here — otherwise the original
    rerun child has already exited and the PID now belongs to an
    unrelated process.
    """

    pid: int
    comm: str


def _wait_tracked_exit(tracked: _TrackedPid, timeout: float) -> bool:
    """Wait until the tracked process exits or its comm changes.

    Returns True if the PID is no longer alive OR its comm no longer
    matches what we captured (i.e. PID was reused — treat as "gone").
    Returns False if the original process is still alive after timeout.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if _read_comm(tracked.pid) != tracked.comm:
            return True
        time.sleep(0.05)
    return _read_comm(tracked.pid) != tracked.comm


@dataclass(frozen=True)
class RerunConfig:
    """Tunable parameters for `RerunBridge.start`. All defaults match the
    common dev workstation setup so a fresh sim launch works without
    extra config."""

    application_id: str = "aeros-sim"
    mode: ViewerMode = "web"
    web_port: int = 9090
    grpc_port: int = 9876
    open_browser: bool = False
    log_root: str = "world"


class RerunBridge:
    """Thin wrapper over the rerun-sdk `init` / `serve_*` / `log` calls.

    Soft-imports `rerun` so a headless / non-sim install can still import
    `aeros.sim` without crashing — the log methods become no-ops in that case.
    """

    def __init__(self, config: RerunConfig) -> None:
        self._config = config
        self._enabled = False
        self._rr: Any | None = None
        #  / : tracking entries for `rerun` subprocesses that
        # materialized during _activate. Each carries the PID *and* the
        # /proc/<pid>/comm value at capture time so shutdown can detect
        # PID reuse before signalling. Empty unless mode="spawn" actually
        # launched a viewer.
        self._spawned_rerun_pids: list[_TrackedPid] = []

    # ----- factory ----- #

    @classmethod
    def start(
        cls,
        application_id: str = "aeros-sim",
        *,
        mode: ViewerMode = "web",
        web_port: int = 9090,
        grpc_port: int = 9876,
        open_browser: bool = False,
        log_root: str = "world",
    ) -> RerunBridge:
        """Initialize Rerun and (depending on mode) start a viewer host."""
        cfg = RerunConfig(
            application_id=application_id,
            mode=mode,
            web_port=web_port,
            grpc_port=grpc_port,
            open_browser=open_browser,
            log_root=log_root,
        )
        bridge = cls(cfg)
        bridge._activate()
        return bridge

    @classmethod
    def disabled(cls) -> RerunBridge:
        """Return a no-op bridge for tests / headless runs.

        All log methods become no-ops; useful when MuJoCoRuntime is exercised
        from pytest without wanting to launch a Rerun process.
        """
        return cls(RerunConfig(mode="none"))

    # ----- lifecycle ----- #

    def _activate(self) -> None:
        try:
            import rerun as rr
        except ImportError:
            logger.warning("rerun-sdk not installed; RerunBridge disabled.")
            return
        self._rr = rr
        logger.info("RerunBridge: rr.init starting (app=%s)", self._config.application_id)
        rr.init(self._config.application_id, spawn=False)
        logger.info("RerunBridge: rr.init complete")
        # snapshot existing rerun processes so any new one
        # appearing during the spawn-related calls below can be tracked
        # and signaled at shutdown. Empty for mode="connect"/"none";
        # also empty for mode="web" today (in-process server) but we
        # snapshot unconditionally so a future rerun-sdk that subprocesses
        # the gRPC server is still cleaned up.
        rerun_pids_before = _list_rerun_pids()
        if self._config.mode == "web":
            # serve_grpc returns the URL of the gRPC source; serve_web_viewer
            # accepts that URL as `connect_to=` so the served viewer auto-
            # connects to OUR data instead of showing the rerun.io welcome
            # page. Without `connect_to`, browsers landing on :9090 see a
            # blank "Add a recording" prompt.
            #
            # default_blueprint sets the initial layout: a 3D Spatial view
            # rooted at /world. Without this, the viewer opens with only a
            # table+timeline panel and the operator has to manually drag
            # /world/robot into a new view to see the actual robot model
            # — demo-blocking surprise on a fresh visit.
            logger.info("RerunBridge: building blueprint")
            default_bp = self._build_default_blueprint(rr)
            logger.info("RerunBridge: blueprint built")
            grpc_url: str | None = None
            logger.info("RerunBridge: serve_grpc starting on :%d", self._config.grpc_port)
            grpc_ok, grpc_url = self._call_server_with_timeout(
                "rr.serve_grpc",
                rr.serve_grpc,
                grpc_port=self._config.grpc_port,
                default_blueprint=default_bp,
            )
            if grpc_ok:
                logger.info("RerunBridge: serve_grpc returned %s", grpc_url)
            logger.info("RerunBridge: serve_web_viewer starting on :%d", self._config.web_port)
            web_ok, _ = self._call_server_with_timeout(
                "rr.serve_web_viewer",
                rr.serve_web_viewer,
                web_port=self._config.web_port,
                open_browser=self._config.open_browser,
                connect_to=grpc_url,
            )
            if web_ok:
                logger.info("RerunBridge: serve_web_viewer returned")
            logger.info(
                "RerunBridge web viewer at http://localhost:%d (gRPC %s)",
                self._config.web_port,
                grpc_url or f":{self._config.grpc_port}",
            )
        elif self._config.mode == "spawn":
            with suppress(Exception):
                rr.spawn(port=self._config.grpc_port)
        elif self._config.mode == "connect":
            # rerun-sdk 0.30+ requires the URL with the rerun+http:// scheme
            # and a /proxy pathname; the bare host:port form silently
            # raises "invalid endpoint" inside the suppress() block,
            # which is why earlier connect-mode bridges appeared to log
            # an initial geometry frame (via the in-process recording
            # buffer) but no subsequent log_state pushes ever reached
            # the standalone viewer.
            with suppress(Exception):
                rr.connect_grpc(f"rerun+http://localhost:{self._config.grpc_port}/proxy")
        # mode == "none": init only, no viewer.
        new_pids = sorted(_list_rerun_pids() - rerun_pids_before)
        tracked: list[_TrackedPid] = []
        for pid in new_pids:
            comm = _read_comm(pid)
            if comm is None:
                # Process exited before we could capture its comm — nothing
                # to clean up later. Skip silently.
                continue
            tracked.append(_TrackedPid(pid=pid, comm=comm))
        if tracked:
            logger.info(
                "RerunBridge: tracking spawned rerun pid(s) %s for shutdown cleanup",
                [t.pid for t in tracked],
            )
        self._spawned_rerun_pids = tracked
        self._enabled = True

    def _call_server_with_timeout(
        self,
        label: str,
        fn: Any,
        **kwargs: Any,
    ) -> tuple[bool, Any | None]:
        results: queue.Queue[tuple[bool, Any]] = queue.Queue(maxsize=1)

        def run() -> None:
            try:
                results.put((True, fn(**kwargs)))
            except Exception as exc:  # noqa: BLE001 — rerun server startup is best-effort
                results.put((False, exc))

        thread = threading.Thread(target=run, name=f"RerunBridge-{label}", daemon=True)
        thread.start()
        thread.join(_SERVER_START_TIMEOUT_S)
        if thread.is_alive():
            logger.error(
                "%s did not return within %.1fs; continuing with viewer startup degraded",
                label,
                _SERVER_START_TIMEOUT_S,
            )
            return False, None

        ok, result = results.get_nowait()
        if ok:
            return True, result
        logger.exception("%s failed; viewer startup degraded", label, exc_info=result)
        return False, None

    def _build_default_blueprint(self, rr: Any) -> Any | None:
        """Construct the default viewer layout.

        Horizontal split with the 3D scene on the left (~62% width) and a
        TextLog "Audit log" sidebar on the right (~38%) — wider than a 3:1
        sidebar so the narration is readable in 1280×720 screen recordings.
        Falls back to None if rr.blueprint isn't available (older
        rerun-sdk versions); the viewer opens with the default table
        layout in that case.
        """
        try:
            blueprint = rr.blueprint
            return blueprint.Blueprint(
                blueprint.Horizontal(
                    blueprint.Spatial3DView(
                        origin=f"/{self._config.log_root}",
                        name="3D",
                    ),
                    blueprint.TextLogView(
                        origin=f"/{self._config.log_root}/log",
                        name="Audit log",
                    ),
                    column_shares=[5, 3],
                ),
                collapse_panels=True,
            )
        except Exception:  # noqa: BLE001 — any blueprint API error degrades gracefully
            logger.warning("rerun blueprint API not usable; viewer will open with default layout")
            return None

    def shutdown(self) -> None:
        """Disconnect from Rerun if connected; idempotent.

        When mode="spawn" launched a detached `rerun_cli/rerun`
        subprocess (`--serve-web --port <grpc>`), `disconnect()` only tears
        down the recording stream — the viewer keeps its ports. We SIGTERM
        each tracked PID, wait briefly, then SIGKILL stragglers so
        `bridge-down` releases ports without waiting on `wait_bridge_ports_free`.

        Re-read `/proc/<pid>/comm` and only signal when the live
        value still matches the comm captured at spawn. Under high process
        churn the original rerun child could exit and its PID be reused by
        an unrelated process before shutdown runs; signalling that PID
        would terminate the wrong service.
        """
        if not self._enabled or self._rr is None:
            return
        with suppress(Exception):
            self._rr.disconnect()
        for tracked in self._spawned_rerun_pids:
            current = _read_comm(tracked.pid)
            if current != tracked.comm:
                logger.debug(
                    "RerunBridge: pid %d comm changed from %r to %r; "
                    "skipping SIGTERM (PID reuse guard, )",
                    tracked.pid,
                    tracked.comm,
                    current,
                )
                continue
            with suppress(ProcessLookupError, PermissionError):
                os.kill(tracked.pid, signal.SIGTERM)
        for tracked in self._spawned_rerun_pids:
            if _wait_tracked_exit(tracked, _RERUN_SHUTDOWN_GRACE_S):
                continue
            logger.warning(
                "RerunBridge: rerun pid %d did not exit within %.1fs of SIGTERM; sending SIGKILL",
                tracked.pid,
                _RERUN_SHUTDOWN_GRACE_S,
            )
            # Re-verify comm one more time so the SIGKILL never targets a
            # PID-reused unrelated process.
            if _read_comm(tracked.pid) != tracked.comm:
                continue
            with suppress(ProcessLookupError, PermissionError):
                os.kill(tracked.pid, signal.SIGKILL)
        self._spawned_rerun_pids = []
        self._enabled = False

    @property
    def enabled(self) -> bool:
        return self._enabled

    # ----- logging primitives ----- #

    def _entity(self, *parts: str) -> str:
        return "/".join((self._config.log_root, *parts))

    def set_time(self, seconds: float) -> None:
        """Advance the Rerun timeline to `seconds`. Group all logs from a sim
        step under one wall-clock timestamp on the viewer side.

        rerun 0.21 deprecated `set_time_seconds`; 0.30+ uses
        `set_time(timeline, duration=...)` for relative time. Try the new
        signature first, fall back if running against an older sdk.
        """
        if not self._enabled or self._rr is None:
            return
        try:
            self._rr.set_time("sim_time", duration=seconds)
        except (TypeError, AttributeError):  # pragma: no cover — older rerun fallback
            with suppress(AttributeError):
                self._rr.set_time_seconds("sim_time", seconds)

    def log_state(self, rt: MuJoCoRuntime) -> None:
        """Log a Transform3D for every body in the MuJoCo model.

        Reads xpos / xquat from the runtime under its lock so the snapshot is
        consistent with the qpos at this sim time.
        """
        if not self._enabled or self._rr is None:
            return
        import mujoco

        rr = self._rr
        with rt._lock:  # noqa: SLF001 — bridge is part of sim layer's contract
            mujoco.mj_forward(rt.model, rt.data)
            t = float(rt.data.time)
            xpos = np.array(rt.data.xpos, copy=True)
            xquat = np.array(rt.data.xquat, copy=True)

        self.set_time(t)
        for bid in range(rt.model.nbody):
            name = mujoco.mj_id2name(rt.model, mujoco.mjtObj.mjOBJ_BODY, bid)
            if not name:
                continue
            entity = self._entity("robot", name)
            quat_wxyz = xquat[bid]
            # rerun's Quaternion expects xyzw order
            quat_xyzw = [quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]]
            rr.log(
                entity,
                rr.Transform3D(
                    translation=xpos[bid].tolist(),
                    rotation=rr.Quaternion(xyzw=quat_xyzw),
                ),
            )

    def log_geometry(self, rt: MuJoCoRuntime) -> None:
        """Log every MuJoCo geom as a static Rerun primitive once at startup.

        Without this, the 3D viewport is empty — log_state only emits
        Transform3D for each body, which positions invisible frames.
        log_geometry attaches the actual visible shape (box/sphere/
        cylinder/capsule/mesh) to each body entity. Subsequent body
        transforms in log_state propagate to the attached geometry
        automatically because Rerun applies parent Transform3D to
        children.

        Each geom logs once as static (no time index) with `static=True`
        so it persists across the whole session.
        """
        if not self._enabled or self._rr is None:
            return
        import mujoco

        rr = self._rr
        # Pin the world's axis convention so Rerun's default camera renders
        # the scene with +Z pointing up (matching MuJoCo). Without this,
        # the auto-fit view tilts the workshop because rerun otherwise
        # assumes the engine's default orientation.
        with suppress(Exception):
            rr.log(
                f"/{self._config.log_root}",
                rr.ViewCoordinates.RIGHT_HAND_Z_UP,
                static=True,
            )

        with rt._lock:  # noqa: SLF001
            model = rt.model
            ngeom = int(model.ngeom)

        for gid in range(ngeom):
            try:
                self._log_one_geom(rt, model, mujoco, rr, gid)
            except Exception:  # noqa: BLE001 — never let one bad geom kill viz
                logger.debug("log_geometry: skipped geom %d", gid, exc_info=True)

    def _log_one_geom(self, rt: MuJoCoRuntime, model: Any, mujoco: Any, rr: Any, gid: int) -> None:
        body_id = int(model.geom_bodyid[gid])
        body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id) or f"body_{body_id}"
        geom_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or f"geom_{gid}"
        entity = self._entity("robot", body_name, geom_name)

        gtype = int(model.geom_type[gid])
        size = np.array(model.geom_size[gid], copy=True)
        pos = np.array(model.geom_pos[gid], copy=True)  # body-local
        quat_wxyz = np.array(model.geom_quat[gid], copy=True)
        # Resolve display colour: prefer material rgba (this is what Franka /
        # Go2 / most modern MJCFs use); fall back to per-geom rgba; final
        # fall back to neutral grey. Without the material lookup, every geom
        # ends up at MuJoCo's default 0.5/0.5/0.5 and the whole robot is
        # uniformly grey instead of showing the real white/black scheme.
        matid = int(model.geom_matid[gid])
        if matid >= 0:
            rgba = np.array(model.mat_rgba[matid], copy=True)
        else:
            rgba = np.array(model.geom_rgba[gid], copy=True)
        color = (int(rgba[0] * 255), int(rgba[1] * 255), int(rgba[2] * 255))

        # Always log the body-local transform first so the geom sits where
        # MJCF says it should relative to the body.
        rr.log(
            entity,
            rr.Transform3D(
                translation=pos.tolist(),
                rotation=rr.Quaternion(
                    xyzw=[quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]],
                ),
            ),
            static=True,
        )

        if gtype == mujoco.mjtGeom.mjGEOM_BOX:
            rr.log(
                entity,
                rr.Boxes3D(half_sizes=[size.tolist()], colors=[color]),
                static=True,
            )
        elif gtype == mujoco.mjtGeom.mjGEOM_SPHERE:
            rr.log(
                entity,
                rr.Points3D(positions=[[0.0, 0.0, 0.0]], radii=[float(size[0])], colors=[color]),
                static=True,
            )
        elif gtype in (mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_CAPSULE):
            # Approximate as a box with sx=sy=radius, sz=half_length. Not
            # geometrically perfect but visually distinguishable.
            r = float(size[0])
            half_len = float(size[1])
            rr.log(
                entity,
                rr.Boxes3D(half_sizes=[[r, r, half_len]], colors=[color]),
                static=True,
            )
        elif gtype == mujoco.mjtGeom.mjGEOM_MESH:
            mesh_id = int(model.geom_dataid[gid])
            if mesh_id < 0:
                return
            self._log_mesh(rr, entity, model, mesh_id, color)
        elif gtype == mujoco.mjtGeom.mjGEOM_PLANE:
            # Log as a large flat box so the floor is visible.
            extent = max(float(size[0]), 5.0) if size[0] > 0 else 5.0
            rr.log(
                entity,
                rr.Boxes3D(
                    half_sizes=[[extent, extent, 0.001]],
                    colors=[color or (200, 200, 200)],
                ),
                static=True,
            )
        # Unsupported types (ELLIPSOID / HFIELD / SDF) are silently skipped —
        # they're rare in modern manipulator / quadruped MJCFs.

    def _log_mesh(
        self,
        rr: Any,
        entity: str,
        model: Any,
        mesh_id: int,
        color: tuple[int, int, int],
    ) -> None:
        """Extract a triangle mesh from the MuJoCo model and log it as Mesh3D.

        MuJoCo lays out mesh_vert and mesh_face as 2D arrays of shape
        (n_total_verts, 3) and (n_total_faces, 3) respectively. The
        per-mesh slices are mesh_vert[vert_start : vert_start + vert_count]
        and mesh_face[face_start : face_start + face_count]. Face indices
        within a slice are ALREADY local to that mesh (range 0..v_count-1)
        — no global-to-local rebase needed.
        """
        v_start = int(model.mesh_vertadr[mesh_id])
        v_count = int(model.mesh_vertnum[mesh_id])
        f_start = int(model.mesh_faceadr[mesh_id])
        f_count = int(model.mesh_facenum[mesh_id])
        if v_count <= 0 or f_count <= 0:
            return
        verts = np.array(
            model.mesh_vert[v_start : v_start + v_count],
            dtype=np.float32,
        )
        faces = np.array(
            model.mesh_face[f_start : f_start + f_count],
            dtype=np.uint32,
        )
        if faces.size == 0 or faces.max() >= v_count:
            logger.debug(
                "mesh %d: face indices out of bounds (%d >= %d); skipping",
                mesh_id,
                int(faces.max()) if faces.size else -1,
                v_count,
            )
            return
        rr.log(
            entity,
            rr.Mesh3D(
                vertex_positions=verts,
                triangle_indices=faces,
                albedo_factor=color,
            ),
            static=True,
        )

    def log_target(
        self,
        xyz: NDArray[np.float64],
        *,
        label: str = "target",
        color: tuple[int, int, int] = (255, 200, 0),
    ) -> None:
        """Drop a marker at a goal position so the operator sees what the LLM asked for."""
        if not self._enabled or self._rr is None:
            return
        rr = self._rr
        rr.log(
            self._entity("target"),
            rr.Points3D(
                positions=[xyz.tolist()],
                radii=[0.02],
                colors=[color],
                labels=[label],
            ),
        )

    def log_text(self, message: str, *, level: str = "info") -> None:
        """Write a free-form note onto the timeline (verdict, deny reason, etc.)."""
        if not self._enabled or self._rr is None:
            return
        rr = self._rr
        rr.log(
            self._entity("log"),
            rr.TextLog(message, level=level),
        )

    # ----- context manager sugar ----- #

    def __enter__(self) -> RerunBridge:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.shutdown()
