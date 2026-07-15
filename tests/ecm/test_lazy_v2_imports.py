"""ECM v2 dispatchers stay importable in a bare-bones bridge install.

A ``[bridge,mcp,providers]``-only install (or the Docker ``bridge``
image which only has those extras) does not have ``numpy`` / ``scipy``
/ ``onnxruntime`` / ``opencv-python-headless`` / ``mujoco``. The ECM
dispatcher must still import and instantiate cleanly so the FastAPI
app boots and the registry is reachable; only the v2 *execute* path
needs the optional extras, and a missing-extras failure there should
surface as ``PerceptionFallback`` / ``ManipulationPlannerFallback``
rather than an ``ImportError`` at module-import time.

The simulated bare install is enforced inside a subprocess: setting
``numpy`` etc. to ``None`` in :data:`sys.modules` of the in-process
test would corrupt cached references for sibling tests in the same
session (``aeros.manipulation`` etc. are imported eagerly by other
test modules and re-importing them mid-session leaves stale module
attributes on the parent package). A subprocess gives us a clean
interpreter for the import-time contract check, and the contract is
exactly what  cares about: the bridge process must boot.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


# Modules pulled by the v2 paths. Setting them to ``None`` in
# sys.modules makes any ``import <name>`` raise
# ``ModuleNotFoundError("import of <name> halted; None in sys.modules")``.
_OPTIONAL_DEPS = ("numpy", "scipy", "onnxruntime", "cv2", "mujoco")


def _run_in_clean_subprocess(body: str) -> subprocess.CompletedProcess[str]:
    """Run a Python snippet in a subprocess that pre-blocks the optional deps.

    The snippet runs after ``sys.modules`` has been seeded with
    ``None`` for each optional extra, simulating the
    ``[bridge,mcp,providers]``-only install. ``stdout`` / ``stderr`` /
    ``returncode`` are returned so the caller can assert on the exact
    outcome.
    """
    prelude = "import sys\n" + "\n".join(f"sys.modules[{dep!r}] = None" for dep in _OPTIONAL_DEPS)
    body_clean = textwrap.dedent(body)
    script = prelude + "\n" + body_clean
    return subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )


def test_locate_object_ecm_imports_without_perception_deps() -> None:
    """`bridge.app.ecm.locate_object` is importable + instantiable
    without numpy / onnxruntime / cv2 (the [perception] extras).

    Pre-: the module-top imports of ``aeros.perception.detector``
    and ``aeros.perception.lift`` pulled numpy unconditionally, so a
    ``[bridge,mcp,providers]``-only install crashed on
    ``_build_ecm_registry``'s first ``import bridge.app.ecm.locate_object``.
    """
    result = _run_in_clean_subprocess(
        textwrap.dedent("""\
            from bridge.app.ecm.locate_object import LocateObjectECM
            ecm = LocateObjectECM()
            assert ecm.capability == "perception.locate_object"
            print("OK")
        """),
    )
    assert result.returncode == 0, (
        f"locate_object import failed in bare-install simulation:\n"
        f"--- stdout ---\n{result.stdout}\n"
        f"--- stderr ---\n{result.stderr}"
    )
    assert "OK" in result.stdout


def test_grasp_and_place_ecm_imports_without_planner_deps() -> None:
    """`bridge.app.ecm.grasp_and_place` is importable + instantiable
    without numpy / scipy / mujoco (the [planner] / [sim] extras).

    Pre-: the module-top ``import numpy as np`` and
    ``from aeros.manipulation import RRTConnectPlanner`` (lazy in the
    package init but still pulls numpy on attribute resolution) made
    the bridge default-install crash before any `/api/intent` could be
    served.
    """
    result = _run_in_clean_subprocess(
        textwrap.dedent("""\
            from bridge.app.ecm.grasp_and_place import GraspAndPlaceECM
            ecm = GraspAndPlaceECM()
            assert ecm.capabilities == ["manipulation.grasp", "manipulation.place"]
            print("OK")
        """),
    )
    assert result.returncode == 0, (
        f"grasp_and_place import failed in bare-install simulation:\n"
        f"--- stdout ---\n{result.stdout}\n"
        f"--- stderr ---\n{result.stderr}"
    )
    assert "OK" in result.stdout


def test_bridge_app_main_imports_without_optional_deps() -> None:
    """The FastAPI ``app`` builds with no optional extras present.

    The acceptance criterion of : ``python -c "from
    bridge.app.main import app"`` succeeds with only ``[bridge,mcp,
    providers]`` installed. ``_build_ecm_registry`` is called during
    app construction and must not pull numpy.
    """
    result = _run_in_clean_subprocess(
        textwrap.dedent("""\
            from bridge.app.main import app
            assert app is not None
            print("OK")
        """),
    )
    assert result.returncode == 0, (
        f"bridge.app.main import failed in bare-install simulation:\n"
        f"--- stdout ---\n{result.stdout}\n"
        f"--- stderr ---\n{result.stderr}"
    )
    assert "OK" in result.stdout


def test_locate_object_execute_missing_perception_deps_routes_to_v1() -> None:
    """The v2 execute path converts missing [perception] extras into fallback.

    This covers the bridge-only runtime path  fixed: the module can
    import without optional extras, and an active v2 request still returns
    a governed v1 result instead of leaking ImportError to the caller.
    """
    result = _run_in_clean_subprocess(
        textwrap.dedent("""\
            import asyncio

            from bridge.app.ecm.locate_object import LocateObjectECM

            class Position:
                x = 0.4
                y = -0.2
                z = 0.7

            class Robot:
                async def get_position(self):
                    return Position()

                def render_rgbd(self):
                    raise AssertionError("missing deps should fail before render")

            async def main():
                ecm = LocateObjectECM(
                    robot=Robot(),
                    active_version_provider=lambda: "1.1.0",
                )
                result = await ecm.execute(skill=object(), world_state={})
                assert result["fallback"] is True
                assert result["fallback_reason"] == "missing_dependency"
                assert result["object_pose"] == [0.4, -0.2, 0.7]
                print("OK")

            asyncio.run(main())
        """),
    )
    assert result.returncode == 0, (
        f"locate_object execute failed in bare-install simulation:\n"
        f"--- stdout ---\n{result.stdout}\n"
        f"--- stderr ---\n{result.stderr}"
    )
    assert "OK" in result.stdout


def test_grasp_and_place_execute_missing_planner_deps_routes_to_v1() -> None:
    """The place v2 execute path converts missing [planner] extras into fallback."""
    result = _run_in_clean_subprocess(
        textwrap.dedent("""\
            import asyncio

            from bridge.app.ecm.grasp_and_place import GraspAndPlaceECM

            class Position:
                def __init__(self, x, y, z):
                    self.x = x
                    self.y = y
                    self.z = z

            class MoveResult:
                def __init__(self, position):
                    self.success = True
                    self.actual_position = position

            class ReleaseResult:
                success = True

            class Robot:
                _rt = object()

                async def get_position(self):
                    return Position(0.2, 0.0, 0.3)

                async def move_to(self, position):
                    return MoveResult(position)

                async def move_along_joint_path(self, path):
                    raise AssertionError("missing deps should fail before planning")

                async def release(self):
                    return ReleaseResult()

            class Skill:
                skill_id = "manipulation.place"
                parameters = {"place_x": 0.5, "place_y": 0.1, "place_z": 0.4}

            async def main():
                ecm = GraspAndPlaceECM(
                    robot=Robot(),
                    active_version_provider=lambda: "1.1.0",
                )
                result = await ecm.execute(skill=Skill(), world_state={})
                assert result["fallback"] is True
                assert result["fallback_reason"] == "missing_dependency"
                assert result["success"] is True
                assert result["actual_xyz"] == (0.5, 0.1, 0.4)
                print("OK")

            asyncio.run(main())
        """),
    )
    assert result.returncode == 0, (
        f"grasp_and_place execute failed in bare-install simulation:\n"
        f"--- stdout ---\n{result.stdout}\n"
        f"--- stderr ---\n{result.stderr}"
    )
    assert "OK" in result.stdout


def test_navigate_execute_missing_mapping_deps_routes_to_v1() -> None:
    """The navigation v2 execute path converts missing mapping/sim deps into fallback."""
    result = _run_in_clean_subprocess(
        textwrap.dedent("""\
            import asyncio

            from bridge.app.ecm.navigate import NavigateECM

            class Position:
                def __init__(self, x, y, z):
                    self.x = x
                    self.y = y
                    self.z = z

            class MoveResult:
                def __init__(self, position):
                    self.success = True
                    self.actual_position = position
                    self.duration = 0.05

            class Robot:
                _rt = object()

                async def get_position(self):
                    return Position(0.0, 0.0, 0.3)

                async def move_to(self, position):
                    return MoveResult(position)

            class Skill:
                skill_id = "navigation.move_to"
                parameters = {"x": 1.0, "y": 0.5, "z": 0.3}

            async def main():
                ecm = NavigateECM(
                    robot=Robot(),
                    active_version_provider=lambda: "1.1.0",
                )
                result = await ecm.execute(skill=Skill(), world_state={})
                assert result["fallback"] is True
                assert result["fallback_reason"] == "missing_dependency"
                assert result["arrived"] is True
                assert result["target"] == [1.0, 0.5, 0.3]
                print("OK")

            asyncio.run(main())
        """),
    )
    assert result.returncode == 0, (
        f"navigate execute failed in bare-install simulation:\n"
        f"--- stdout ---\n{result.stdout}\n"
        f"--- stderr ---\n{result.stderr}"
    )
    assert "OK" in result.stdout


@pytest.mark.parametrize("dep", _OPTIONAL_DEPS)
def test_optional_dep_is_actually_blocked(dep: str) -> None:
    """Sanity: the subprocess actually does block the optional dep.

    Without this guard the suite would silently green-pass if the
    sys.modules sentinel mechanism stops working, masking a real
     regression.
    """
    result = _run_in_clean_subprocess(
        textwrap.dedent(f"""\
            try:
                import {dep}
            except ModuleNotFoundError as exc:
                print("BLOCKED")
            else:
                print("LEAKED")
        """),
    )
    assert "BLOCKED" in result.stdout, result.stdout
