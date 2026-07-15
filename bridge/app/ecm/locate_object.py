"""ECM for the perception.locate_object capability — v1 + v2.

The bridge dispatches a single ``LocateObjectECM`` instance per
capability, but two versions live behind it:

* **v1** (``_LocateObjectV1``) — the historical placeholder that
  reports the robot's own end-effector pose as the "detected object
  pose". Always loaded; serves as the governed fallback when v2
  raises :class:`aeros.perception.PerceptionFallback`.

* **v2** (``_LocateObjectV2``) — real RGB-D 3D detection via
  :mod:`aeros.perception` (YOLOX-tiny ONNX + 2D bbox lift to world
  frame). Lazy-initialised on the first request that arrives while
  v2 is active so a sim deploy that never flips the active version
  pays no startup cost.

The active version is read on every call from a
``state.active_ecm_versions[...]``-backed callable so the canary
stage's mid-window flip lands immediately. The v2 response is a
strict superset of v1: any downstream skill that already
parsed v1 keeps working unchanged.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from packaging.version import InvalidVersion, Version

# Only the lightweight :class:`PerceptionFallback` exception is imported
# eagerly — it has no numpy / onnx / cv2 dependency, so the dispatcher's
# ``except PerceptionFallback`` clause is wireable in a bare-bones
# ``[bridge,mcp,providers]`` install. The heavy detector + lift modules
# (which pull numpy at top-level) are deferred to ``_LocateObjectV2``;
# see .
from aeros.perception import PerceptionFallback

if TYPE_CHECKING:
    from aeros.interfaces import Robot
    from aeros.perception.detector import YoloxTinyDetector
    from aeros.providers.types import ProposedSkill

logger = logging.getLogger(__name__)


# v2 introduction is the 1.1.0 minor bump (contract
# response is a strict superset of v1, balanced persona admits a
# soaked minor bump without force_*). Any version >= 1.1 routes to
# v2; 1.0.x stays on the placeholder. Unparseable versions fail
# closed to v1 — better to keep the placeholder than to crash a
# real-perception path on a typo.
_V2_MIN_VERSION = Version("1.1.0")


def _v1_default_version() -> str:
    """Default active-version provider when the bridge wires none."""
    return "1.0.0"


def _is_v2(active: str) -> bool:
    try:
        return Version(active) >= _V2_MIN_VERSION
    except InvalidVersion:
        logger.warning(
            "locate_object: active version %r is not a valid semver — "
            "falling back to v1",
            active,
        )
        return False


class LocateObjectECM:
    """Version-aware dispatcher for ``perception.locate_object``.

    Parameters:
      robot: optional Robot ABC backend. v1 reads its end-effector
        position; v2 reads its ``render_rgbd()`` if present.
      active_version_provider: callable returning the currently-active
        ECM version string (e.g. ``lambda: state.active_ecm_versions[
        'perception.locate_object']``). Resolved on each ``execute``
        call so canary mid-window flips take effect immediately.
    """

    capability = "perception.locate_object"

    def __init__(
        self,
        robot: "Robot | None" = None,
        *,
        active_version_provider: Callable[[], str] | None = None,
    ) -> None:
        self._robot = robot
        self._active_version: Callable[[], str] = (
            active_version_provider or _v1_default_version
        )
        self._v1 = _LocateObjectV1(robot=robot)
        self._v2: _LocateObjectV2 | None = None

    async def execute(
        self,
        *,
        skill: "ProposedSkill",
        world_state: dict[str, Any],
    ) -> dict[str, Any]:
        """Dispatch to v1 or v2 per the active version.

        v2 failures (``PerceptionFallback``) downgrade to v1 and stamp
        ``fallback=true`` plus ``fallback_reason`` on the result.
        """
        active = self._active_version()
        if not _is_v2(active):
            return await self._v1.execute(skill=skill, world_state=world_state)

        v2 = self._get_v2()
        try:
            return await v2.execute(skill=skill, world_state=world_state)
        except PerceptionFallback as exc:
            logger.warning(
                "locate_object v2 fallback (reason=%s detail=%s); routing to v1",
                exc.reason,
                exc.detail,
            )
            result = await self._v1.execute(skill=skill, world_state=world_state)
            result["fallback"] = True
            result["fallback_reason"] = exc.reason
            return result

    def _get_v2(self) -> "_LocateObjectV2":
        if self._v2 is None:
            self._v2 = _LocateObjectV2(robot=self._robot)
        return self._v2


class _LocateObjectV1:
    """Historical placeholder — robot EE position as 'object pose'.

    Stays as the governed fallback. The schema returned here is the
    minimum set v2 must preserve verbatim.
    """

    def __init__(self, robot: "Robot | None" = None) -> None:
        self._robot = robot

    async def execute(
        self,
        *,
        skill: "ProposedSkill",
        world_state: dict[str, Any],
    ) -> dict[str, Any]:
        if world_state.get("inject_failure"):
            raise RuntimeError("Object not found in scene")

        if self._robot is None:
            await asyncio.sleep(0.05)
            return {
                "object_pose": [0.3, 0.1, 0.8],
                "confidence": 0.92,
                "note": "ee-position placeholder; real perception not wired",
            }

        pos = await self._robot.get_position()
        return {
            "object_pose": [pos.x, pos.y, pos.z],
            "confidence": 0.5,
            "note": "ee-position placeholder; real perception not wired",
        }


class _LocateObjectV2:
    """Real RGB-D 3D detection via aeros.perception (YOLOX-tiny + lift).

    Holds one detector per ECM-instance lifetime; the ONNX session is
    built inside the detector on first call. Render + inference both
    run in a worker thread so the asyncio loop is not blocked during
    cold load (~3-8 s) or hot inference (~30-50 ms).

    Per , the heavy detector / lift imports are deferred to the
    first ``execute`` call. A ``[bridge,mcp,providers]``-only install
    can construct this class and rely on the dispatcher catching the
    ``PerceptionFallback("missing_dependency", …)`` raised when the
    perception extras are not present.
    """

    def __init__(self, robot: "Robot | None" = None) -> None:
        self._robot = robot
        self._detector: YoloxTinyDetector | None = None
        # : the YOLOX detector is a shared singleton — concurrent
        # ``detector.detect`` calls reuse internal numpy buffers and the ONNX
        # session's tensor allocator, which corrupts under contention.
        # Serialise the detect call (and the lazy detector construction) via
        # a per-instance threading.Lock; the cost is sequencing v2 inference
        # under load, which is acceptable given the alternatives
        # (per-call recreate is ~3-8 s; thread-local state is brittle).
        self._inference_lock = threading.Lock()

    async def execute(
        self,
        *,
        skill: "ProposedSkill",
        world_state: dict[str, Any],
    ) -> dict[str, Any]:
        if world_state.get("inject_failure"):
            # v1 parity — failure injection bypasses perception entirely.
            raise RuntimeError("Object not found in scene")

        if self._robot is None or not hasattr(self._robot, "render_rgbd"):
            raise PerceptionFallback(
                "no_renderer",
                "active robot backend does not expose render_rgbd()",
            )

        # Defer optional-extra imports until v2 is actually invoked. A
        # ``[bridge,mcp,providers]``-only install is missing numpy /
        # onnxruntime / opencv-python-headless; converting that into a
        # ``PerceptionFallback("missing_dependency", …)`` lets the
        # dispatcher route to v1 instead of crashing the request.
        try:
            from aeros.perception.detector import (
                DETECTOR_NAME,
                DETECTOR_VERSION,
                YoloxTinyDetector,
            )
            from aeros.perception.lift import lift_2d_to_3d
        except ImportError as exc:
            raise PerceptionFallback(
                "missing_dependency",
                f"aeros[perception] not installed: {exc}",
            ) from exc

        frame = await asyncio.to_thread(self._render_safe)
        detections = await asyncio.to_thread(self._detect_locked, YoloxTinyDetector, frame["rgb"])
        if not detections:
            raise PerceptionFallback(
                "no_detection",
                "detector returned no candidates above the confidence threshold",
            )

        d2 = detections[0]
        d3 = lift_2d_to_3d(d2, depth=frame["depth"], camera_info=frame["camera_info"])

        x, y, z = d3.point_world
        return {
            # --- v1 schema (kept verbatim) ---
            "object_pose": [x, y, z],
            "confidence": float(d2.confidence),
            "note": f"{DETECTOR_NAME} @ {d2.class_name}, {d2.confidence:.2f}",
            # --- v2 additions ---
            "detection_class": d2.class_name,
            "class_id": int(d2.class_id),
            "bbox_2d": [
                float(d2.bbox_xyxy[0]),
                float(d2.bbox_xyxy[1]),
                float(d2.bbox_xyxy[2]),
                float(d2.bbox_xyxy[3]),
            ],
            "depth_m": float(d3.depth_m),
            "frame": d3.frame,
            "detector": {"name": DETECTOR_NAME, "version": DETECTOR_VERSION},
            "fallback": False,
            "fallback_reason": None,
        }

    def _render_safe(self) -> dict[str, Any]:
        """Wrap render_rgbd() so any failure becomes PerceptionFallback."""
        try:
            return self._robot.render_rgbd()  # type: ignore[union-attr]
        except PerceptionFallback:
            raise
        except Exception as exc:  # noqa: BLE001 — wide net; ECM dispatcher reroutes
            raise PerceptionFallback(
                "render_failed",
                f"{type(exc).__name__}: {exc}",
            ) from exc

    def _get_detector(self, detector_cls: type) -> "YoloxTinyDetector":
        if self._detector is None:
            self._detector = detector_cls()
        return self._detector

    def _detect_locked(self, detector_cls: type, rgb: Any) -> list:
        """Run detection under the per-instance inference lock."""
        with self._inference_lock:
            detector = self._get_detector(detector_cls)
            return detector.detect(rgb)
