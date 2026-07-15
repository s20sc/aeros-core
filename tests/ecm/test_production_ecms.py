"""Tests for the production ECMs: navigate, pick_place, inspect, deliver, clean."""

from __future__ import annotations

from pathlib import Path

import pytest

from aeros.ecm.loader import ECMLoader
from aeros.runtime.robot import MockRobot

# All 5 production ECMs
PRODUCTION_ECMS = ["navigate", "pick_place", "inspect", "deliver", "clean"]

# Resolve ecm_library relative to this test file's location (tests/ecm/ -> project root)
ECM_ROOT = Path(__file__).parent.parent.parent / "ecm_library"


# ---------------------------------------------------------------------------
# Loader tests
# ---------------------------------------------------------------------------


def test_all_production_ecms_loadable() -> None:
    """All 5 production ECMs load via ECMLoader."""
    loader = ECMLoader(ECM_ROOT)
    for name in PRODUCTION_ECMS:
        result = loader.load(name)
        version: str = result["metadata"]["version"]
        assert version.startswith("2.") or version.startswith("1."), (
            f"{name}: unexpected version {version!r}"
        )
        assert len(result["skills"]) >= 2, (
            f"{name}: expected >= 2 skills, got {len(result['skills'])}"
        )


def test_each_ecm_has_contract() -> None:
    """Each production ECM has ecm-contract.yaml."""
    for name in PRODUCTION_ECMS:
        contract_path = ECM_ROOT / name / "ecm-contract.yaml"
        assert contract_path.exists(), f"{name}: missing ecm-contract.yaml at {contract_path}"


def test_each_ecm_has_permissions() -> None:
    """Each production ECM has permissions.yaml."""
    for name in PRODUCTION_ECMS:
        permissions_path = ECM_ROOT / name / "permissions.yaml"
        assert permissions_path.exists(), f"{name}: missing permissions.yaml"


def test_each_ecm_metadata_has_required_fields() -> None:
    """Each ECM's ecm.yaml has name, version, description, and skills list."""
    loader = ECMLoader(ECM_ROOT)
    for name in PRODUCTION_ECMS:
        result = loader.load(name)
        meta = result["metadata"]
        assert "name" in meta, f"{name}: missing 'name' field in ecm.yaml"
        assert "version" in meta, f"{name}: missing 'version' field in ecm.yaml"
        assert "description" in meta, f"{name}: missing 'description' field in ecm.yaml"
        assert "skills" in meta, f"{name}: missing 'skills' field in ecm.yaml"
        assert isinstance(meta["skills"], list), f"{name}: 'skills' should be a list"


def test_skills_load_as_modules() -> None:
    """Each production ECM loads at least one valid skill module."""
    loader = ECMLoader(ECM_ROOT)
    for name in PRODUCTION_ECMS:
        result = loader.load(name)
        loaded_modules = [s for s in result["skills"].values() if s is not None]
        assert len(loaded_modules) >= 1, f"{name}: no skill modules loaded successfully"


# ---------------------------------------------------------------------------
# navigate ECM
# ---------------------------------------------------------------------------


def test_navigate_has_expected_skills() -> None:
    """navigate ECM exposes navigate_to, check_path, recover_stuck skills."""
    loader = ECMLoader(ECM_ROOT)
    result = loader.load("navigate")
    assert "navigate_to" in result["skills"]
    assert "check_path" in result["skills"]
    assert "recover_stuck" in result["skills"]


@pytest.mark.asyncio
async def test_navigate_navigate_to_skill_executes() -> None:
    """navigate.navigate_to returns success status with position_error_m."""
    loader = ECMLoader(ECM_ROOT)
    result = loader.load("navigate")
    module = result["skills"]["navigate_to"]["module"]
    output = await module.execute(robot=MockRobot(), context={"target": "home", "tolerance": 0.15})
    assert output["status"] == "success"
    assert "position_error_m" in output
    assert output["position_error_m"] >= 0.0


@pytest.mark.asyncio
async def test_navigate_check_path_returns_clear() -> None:
    """navigate.check_path returns is_clear=True by default."""
    loader = ECMLoader(ECM_ROOT)
    result = loader.load("navigate")
    module = result["skills"]["check_path"]["module"]
    output = await module.execute(robot=MockRobot(), context={"target": "dock"})
    assert output["status"] == "success"
    assert output["is_clear"] is True


@pytest.mark.asyncio
async def test_navigate_check_path_returns_blocked_when_forced() -> None:
    """navigate.check_path returns is_clear=False when force_blocked=True."""
    loader = ECMLoader(ECM_ROOT)
    result = loader.load("navigate")
    module = result["skills"]["check_path"]["module"]
    output = await module.execute(robot=MockRobot(), context={"force_blocked": True})
    assert output["is_clear"] is False


@pytest.mark.asyncio
async def test_navigate_recover_stuck_succeeds() -> None:
    """navigate.recover_stuck returns success on first attempt by default."""
    loader = ECMLoader(ECM_ROOT)
    result = loader.load("navigate")
    module = result["skills"]["recover_stuck"]["module"]
    output = await module.execute(robot=MockRobot(), context={})
    assert output["status"] == "success"
    assert output["attempts"] >= 1


# ---------------------------------------------------------------------------
# pick_place ECM
# ---------------------------------------------------------------------------


def test_pick_place_has_expected_skills() -> None:
    """pick_place ECM exposes all v2 skills."""
    loader = ECMLoader(ECM_ROOT)
    result = loader.load("pick_place")
    for skill_name in [
        "detect_object",
        "plan_grasp",
        "execute_grasp",
        "execute_place",
        "recover_drop",
    ]:
        assert skill_name in result["skills"], f"pick_place: missing skill '{skill_name}'"


@pytest.mark.asyncio
async def test_pick_place_detect_object_finds_cup() -> None:
    """pick_place.detect_object returns cup position with high confidence."""
    loader = ECMLoader(ECM_ROOT)
    result = loader.load("pick_place")
    module = result["skills"]["detect_object"]["module"]
    output = await module.execute(robot=MockRobot(), context={"target_object": "cup"})
    assert output["status"] == "success"
    assert output["object"] == "cup"
    assert output["confidence"] > 0.5
    assert "position" in output


@pytest.mark.asyncio
async def test_pick_place_plan_grasp_computes_poses() -> None:
    """pick_place.plan_grasp returns approach and grasp poses."""
    loader = ECMLoader(ECM_ROOT)
    result = loader.load("pick_place")
    module = result["skills"]["plan_grasp"]["module"]
    output = await module.execute(
        robot=MockRobot(),
        context={"object_position": {"x": 0.35, "y": 0.0, "z": 0.45}},
    )
    assert output["status"] == "success"
    assert "approach_pose" in output
    assert "grasp_pose" in output
    assert output["approach_pose"]["z"] > output["grasp_pose"]["z"]


@pytest.mark.asyncio
async def test_pick_place_execute_grasp_success() -> None:
    """pick_place.execute_grasp verifies grasp with adequate force."""
    loader = ECMLoader(ECM_ROOT)
    result = loader.load("pick_place")
    module = result["skills"]["execute_grasp"]["module"]
    output = await module.execute(
        robot=MockRobot(),
        context={
            "approach_pose": {"x": 0.35, "y": 0.0, "z": 0.60},
            "grasp_pose": {"x": 0.35, "y": 0.0, "z": 0.45},
            "mock_grasp_force_n": 8.5,
        },
    )
    assert output["status"] == "success"
    assert output["grasped"] is True


@pytest.mark.asyncio
async def test_pick_place_execute_grasp_fails_on_low_force() -> None:
    """pick_place.execute_grasp returns failure when force is insufficient."""
    loader = ECMLoader(ECM_ROOT)
    result = loader.load("pick_place")
    module = result["skills"]["execute_grasp"]["module"]
    output = await module.execute(
        robot=MockRobot(),
        context={
            "approach_pose": {"x": 0.35, "y": 0.0, "z": 0.60},
            "grasp_pose": {"x": 0.35, "y": 0.0, "z": 0.45},
            "mock_grasp_force_n": 0.5,
        },
    )
    assert output["status"] == "failed"
    assert "insufficient" in output["reason"]


@pytest.mark.asyncio
async def test_pick_place_execute_place_success() -> None:
    """pick_place.execute_place confirms stable placement."""
    loader = ECMLoader(ECM_ROOT)
    result = loader.load("pick_place")
    module = result["skills"]["execute_place"]["module"]
    output = await module.execute(robot=MockRobot(), context={"mock_residual_force_n": 0.2})
    assert output["status"] == "success"
    assert output["stable"] is True


@pytest.mark.asyncio
async def test_pick_place_recover_drop_success() -> None:
    """pick_place.recover_drop returns success with object located."""
    loader = ECMLoader(ECM_ROOT)
    result = loader.load("pick_place")
    module = result["skills"]["recover_drop"]["module"]
    output = await module.execute(robot=MockRobot(), context={"mock_object_found_after_drop": True})
    assert output["status"] == "success"
    assert output["recovered"] is True


# ---------------------------------------------------------------------------
# inspect ECM
# ---------------------------------------------------------------------------


def test_inspect_has_expected_skills() -> None:
    """inspect ECM exposes scan_target, analyze_image, generate_report."""
    loader = ECMLoader(ECM_ROOT)
    result = loader.load("inspect")
    for skill_name in ["scan_target", "analyze_image", "generate_report"]:
        assert skill_name in result["skills"]


@pytest.mark.asyncio
async def test_inspect_scan_target_captures_images() -> None:
    """inspect.scan_target returns correct image count."""
    loader = ECMLoader(ECM_ROOT)
    result = loader.load("inspect")
    module = result["skills"]["scan_target"]["module"]
    output = await module.execute(
        robot=MockRobot(),
        context={"target_id": "shelf_1", "scan_angles": [0, 90, 180, 270]},
    )
    assert output["status"] == "success"
    assert output["image_count"] == 4
    assert len(output["images"]) == 4


@pytest.mark.asyncio
async def test_inspect_analyze_image_no_anomalies_by_default() -> None:
    """inspect.analyze_image returns empty anomaly list by default."""
    loader = ECMLoader(ECM_ROOT)
    result = loader.load("inspect")
    module = result["skills"]["analyze_image"]["module"]
    images = [{"index": 0, "angle_deg": 0, "mock_path": "/tmp/test.jpg"}]
    output = await module.execute(robot=MockRobot(), context={"images": images})
    assert output["status"] == "success"
    assert output["anomaly_count"] == 0


@pytest.mark.asyncio
async def test_inspect_generate_report_pass_verdict() -> None:
    """inspect.generate_report returns PASS when no anomalies."""
    loader = ECMLoader(ECM_ROOT)
    result = loader.load("inspect")
    module = result["skills"]["generate_report"]["module"]
    output = await module.execute(
        robot=MockRobot(),
        context={"target_id": "unit_5", "image_count": 4, "detections": [], "anomalies": []},
    )
    assert output["status"] == "success"
    assert output["verdict"] == "PASS"
    assert "report" in output


# ---------------------------------------------------------------------------
# deliver ECM
# ---------------------------------------------------------------------------


def test_deliver_has_expected_skills() -> None:
    """deliver ECM exposes pickup, transport, dropoff."""
    loader = ECMLoader(ECM_ROOT)
    result = loader.load("deliver")
    for skill_name in ["pickup", "transport", "dropoff"]:
        assert skill_name in result["skills"]


@pytest.mark.asyncio
async def test_deliver_pickup_success() -> None:
    """deliver.pickup successfully navigates and grasps object."""
    loader = ECMLoader(ECM_ROOT)
    result = loader.load("deliver")
    module = result["skills"]["pickup"]["module"]
    output = await module.execute(
        robot=MockRobot(),
        context={
            "source_location": {"x": 1.0, "y": 0.0},
            "target_object": "box",
            "mock_object_at_source": True,
        },
    )
    assert output["status"] == "success"
    assert output["picked"] is True


@pytest.mark.asyncio
async def test_deliver_transport_no_drop() -> None:
    """deliver.transport completes without dropping when holding is stable."""
    loader = ECMLoader(ECM_ROOT)
    result = loader.load("deliver")
    module = result["skills"]["transport"]["module"]
    output = await module.execute(
        robot=MockRobot(),
        context={"destination_location": {"x": 3.0, "y": 1.0}, "mock_drop_during_transport": False},
    )
    assert output["status"] == "success"
    assert "position_error_m" in output


@pytest.mark.asyncio
async def test_deliver_transport_detects_drop() -> None:
    """deliver.transport returns failed when drop is simulated."""
    loader = ECMLoader(ECM_ROOT)
    result = loader.load("deliver")
    module = result["skills"]["transport"]["module"]
    output = await module.execute(
        robot=MockRobot(),
        context={"destination_location": {"x": 3.0, "y": 1.0}, "mock_drop_during_transport": True},
    )
    assert output["status"] == "failed"
    assert output["reason"] == "object_dropped"


@pytest.mark.asyncio
async def test_deliver_dropoff_confirms_delivery() -> None:
    """deliver.dropoff returns delivered=True with timestamp."""
    loader = ECMLoader(ECM_ROOT)
    result = loader.load("deliver")
    module = result["skills"]["dropoff"]["module"]
    output = await module.execute(
        robot=MockRobot(),
        context={"destination_location": {"x": 3.0, "y": 1.0}, "target_object": "box"},
    )
    assert output["status"] == "success"
    assert output["delivered"] is True
    assert "delivery_timestamp" in output


# ---------------------------------------------------------------------------
# clean ECM
# ---------------------------------------------------------------------------


def test_clean_has_expected_skills() -> None:
    """clean ECM exposes segment_area, plan_coverage, execute_clean, verify_coverage."""
    loader = ECMLoader(ECM_ROOT)
    result = loader.load("clean")
    for skill_name in ["segment_area", "plan_coverage", "execute_clean", "verify_coverage"]:
        assert skill_name in result["skills"]


@pytest.mark.asyncio
async def test_clean_segment_area_creates_grid() -> None:
    """clean.segment_area creates correct number of grid cells."""
    loader = ECMLoader(ECM_ROOT)
    result = loader.load("clean")
    module = result["skills"]["segment_area"]["module"]
    output = await module.execute(
        robot=MockRobot(),
        context={
            "area_bounds": {"min_x": 0.0, "min_y": 0.0, "max_x": 1.5, "max_y": 1.2},
            "cell_size_m": 0.3,
        },
    )
    assert output["status"] == "success"
    assert output["total_cells"] == 20  # 5 cols x 4 rows
    assert len(output["grid_cells"]) == 20


@pytest.mark.asyncio
async def test_clean_plan_coverage_boustrophedon_ordering() -> None:
    """clean.plan_coverage returns boustrophedon-ordered waypoints."""
    loader = ECMLoader(ECM_ROOT)
    result = loader.load("clean")
    module = result["skills"]["plan_coverage"]["module"]

    # 2x2 grid: cells 0,1 in row 0 and cells 2,3 in row 1
    grid_cells = [
        {"id": 0, "row": 0, "col": 0, "center_x": 0.15, "center_y": 0.15, "cleaned": False},
        {"id": 1, "row": 0, "col": 1, "center_x": 0.45, "center_y": 0.15, "cleaned": False},
        {"id": 2, "row": 1, "col": 0, "center_x": 0.15, "center_y": 0.45, "cleaned": False},
        {"id": 3, "row": 1, "col": 1, "center_x": 0.45, "center_y": 0.45, "cleaned": False},
    ]
    output = await module.execute(robot=MockRobot(), context={"grid_cells": grid_cells, "cols": 2})
    assert output["status"] == "success"
    assert output["waypoint_count"] == 4
    assert output["path_type"] == "boustrophedon"
    # Row 0: left-to-right (col 0, col 1); Row 1: right-to-left (col 1, col 0)
    waypoint_cell_ids = [wp["cell_id"] for wp in output["waypoints"]]
    assert waypoint_cell_ids == [0, 1, 3, 2]


@pytest.mark.asyncio
async def test_clean_execute_clean_full_coverage() -> None:
    """clean.execute_clean achieves 100% coverage with no blocked cells."""
    loader = ECMLoader(ECM_ROOT)
    result = loader.load("clean")
    module = result["skills"]["execute_clean"]["module"]
    waypoints = [{"x": 0.15, "y": 0.15, "cell_id": i} for i in range(4)]
    output = await module.execute(robot=MockRobot(), context={"waypoints": waypoints})
    assert output["status"] == "success"
    assert output["coverage_pct"] == 100.0
    assert output["grid_cells_cleaned"] == 4


@pytest.mark.asyncio
async def test_clean_verify_coverage_pass() -> None:
    """clean.verify_coverage returns PASS when all cells cleaned."""
    loader = ECMLoader(ECM_ROOT)
    result = loader.load("clean")
    module = result["skills"]["verify_coverage"]["module"]
    grid_cells = [{"id": i} for i in range(4)]
    output = await module.execute(
        robot=MockRobot(),
        context={
            "grid_cells": grid_cells,
            "cleaned_cells": [0, 1, 2, 3],
            "target_coverage_pct": 95.0,
        },
    )
    assert output["status"] == "success"
    assert output["verdict"] == "PASS"
    assert output["coverage_pct"] == 100.0
    assert output["missed_cells"] == []


@pytest.mark.asyncio
async def test_clean_verify_coverage_fail_with_missed_cells() -> None:
    """clean.verify_coverage returns FAIL when coverage below target."""
    loader = ECMLoader(ECM_ROOT)
    result = loader.load("clean")
    module = result["skills"]["verify_coverage"]["module"]
    grid_cells = [{"id": i} for i in range(10)]
    output = await module.execute(
        robot=MockRobot(),
        context={
            "grid_cells": grid_cells,
            "cleaned_cells": [0, 1, 2],  # only 30%
            "target_coverage_pct": 95.0,
        },
    )
    assert output["status"] == "success"
    assert output["verdict"] == "FAIL"
    assert len(output["missed_cells"]) == 7
