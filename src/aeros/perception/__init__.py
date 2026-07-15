"""aeros.perception — ONNX-based RGB-D 3D detection for ECM v2.

This package is **optional**. Default `pip install aeros` does NOT
install onnxruntime or opencv-python-headless; install with
`pip install aeros[perception]` to make ECM v2 functional. Imports of
this top-level package are kept lazy (the ONNX runtime and cv2 are
only imported when a real detection is requested) so the bridge
process stays cheap for deployments that only ever run v1.

Public surface:

* :class:`PerceptionFallback` — exception raised by the v2 detector
  pipeline when v1 should run instead. Carries a stable reason string
  enumerated in :data:`PerceptionFallback.KNOWN_REASONS`.
* :class:`Detection2D` — dataclass for a single 2D bbox + class +
  confidence (the detector wrapper's output type).
* :class:`Detection3D` — dataclass for a 3D-lifted detection (position
  in world frame + the originating 2D bbox + class + depth).
* :func:`lift_2d_to_3d` — pure function: bbox + depth frame +
  intrinsics + extrinsics → 3D position in world frame.

Attribution: the lift heuristic (25th-percentile depth inside bbox
for robustness against bbox-edge depth noise) was inspired by dimos
(Apache-2.0) — see NOTICE.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from aeros.perception.fallback import PerceptionFallback

if TYPE_CHECKING:
    # Re-export the numpy-dependent symbols for type-checkers without
    # importing numpy at runtime; the actual symbols are resolved
    # lazily via :func:`__getattr__` below. Mirrors the
    # ``aeros.manipulation`` lazy-attr pattern so a default-install
    # bridge process can ``import aeros.perception`` (and catch
    # ``PerceptionFallback``) without paying for numpy.
    from aeros.perception.lift import Detection2D, Detection3D, lift_2d_to_3d


_LAZY_LIFT_ATTRS = frozenset({"Detection2D", "Detection3D", "lift_2d_to_3d"})


def __getattr__(name: str) -> Any:
    """Resolve numpy-dependent lift symbols on first access (PEP 562).

    The lift module imports numpy unconditionally; numpy is only in the
    optional ``[perception]`` (and other) extras, not the default
    install. Deferring the submodule import to first attribute access
    keeps ``import aeros.perception`` viable in a bare-bones install
    so the bridge ECM dispatcher can still catch
    :class:`PerceptionFallback` and route to v1.
    """
    if name in _LAZY_LIFT_ATTRS:
        try:
            from aeros.perception import lift as _lift
        except ModuleNotFoundError as exc:
            raise ImportError(
                f"aeros.perception.{name} requires the optional perception "
                f"dependencies; install with `pip install aeros[perception]`"
            ) from exc
        return getattr(_lift, name)
    raise AttributeError(f"module 'aeros.perception' has no attribute {name!r}")


__all__ = [
    "Detection2D",
    "Detection3D",
    "PerceptionFallback",
    "lift_2d_to_3d",
]
