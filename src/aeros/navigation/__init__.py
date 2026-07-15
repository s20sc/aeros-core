"""Navigation planning module for navigation.move_to ECM v2.

Public surface:

* :class:`NavigationFallback` — the exception ECM v2 raises when the
  planner cannot complete; the bridge dispatcher catches it, routes
  the request to v1 (the placeholder straight-line translate), and
  stamps ``fallback=true`` + a stable ``fallback_reason`` on the
  response.
* :class:`PlanningStatus`, :class:`PlanningResult`, :class:`AStarPlanner`
  — the algorithm surface, importable without ``[mapping]`` extras
  for unit-test mocking via ``__getattr__`` lazy resolution.
* :class:`Costmap` — the 2-D occupancy grid the planner consumes.
  Lazy-loaded for the same reason: the implementation needs numpy.
* :class:`ObstacleSpec` — runtime-injectable axis-aligned bounding box
  in world frame. Plain dataclass with no numpy dependency, so it
  stays top-level for type hints in callsites that can't pay for the
  ``[mapping]`` extra.

The default install does not pull numpy; importing this package is
safe in any context (lesson from  — module-level imports of
optional-extra deps cause regressions for ``import aeros.<module>``
in bare installs). Only :class:`Costmap` and :class:`AStarPlanner`
require numpy, both deferred via PEP 562 ``__getattr__``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from aeros.navigation.fallback import NavigationFallback
from aeros.navigation.obstacles import ObstacleSpec

if TYPE_CHECKING:
    # Re-export the heavy planner types for type-checkers without
    # importing numpy at runtime; the actual symbols are resolved
    # lazily via :func:`__getattr__` below.
    from aeros.navigation.astar import (
        AStarPlanner,
        PlanningResult,
        PlanningStatus,
    )
    from aeros.navigation.costmap import Costmap


_LAZY_ASTAR_ATTRS = frozenset({"AStarPlanner", "PlanningResult", "PlanningStatus"})
_LAZY_COSTMAP_ATTRS = frozenset({"Costmap"})


def __getattr__(name: str) -> Any:
    """Resolve heavy navigation symbols on first access (PEP 562).

    The astar and costmap submodules import numpy unconditionally;
    numpy is in the optional ``[mapping]`` extra, not the default
    install. Deferring submodule imports to first attribute access
    keeps ``import aeros.navigation`` viable in a bare-bones install.
    The error message tells the caller exactly which extra to
    install.
    """
    if name in _LAZY_ASTAR_ATTRS:
        try:
            from aeros.navigation import astar as _astar
        except ModuleNotFoundError as exc:
            raise ImportError(
                f"aeros.navigation.{name} requires the optional mapping "
                f"dependencies; install with `pip install aeros[mapping]`"
            ) from exc
        return getattr(_astar, name)
    if name in _LAZY_COSTMAP_ATTRS:
        try:
            from aeros.navigation import costmap as _costmap
        except ModuleNotFoundError as exc:
            raise ImportError(
                f"aeros.navigation.{name} requires the optional mapping "
                f"dependencies; install with `pip install aeros[mapping]`"
            ) from exc
        return getattr(_costmap, name)
    raise AttributeError(f"module 'aeros.navigation' has no attribute {name!r}")


__all__ = [
    "AStarPlanner",
    "Costmap",
    "NavigationFallback",
    "ObstacleSpec",
    "PlanningResult",
    "PlanningStatus",
]
