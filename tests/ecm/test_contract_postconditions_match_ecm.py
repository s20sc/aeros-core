"""regression: the contract-declared postcondition keys for each
capability must actually appear in the ECM's runtime response.

a contract-drift audit found three contracts whose declared
postconditions used names the ECM never emits (e.g. ``object_pose_estimated``
when the ECM returns ``object_pose``). The drift was harmless to Gate 3
today because :class:`bridge.app.aeros.contract.ContractChecker` only
uses ``view.postconditions`` as the planner-claim vocabulary, but a
future analytics consumer that joins contract postconditions to ECM
output would silently miss every record.

These tests pin the contract <-> ECM-response alignment so a future
JSON edit re-introducing the drift trips on test execution.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest
from bridge.app.aeros.contract import ContractChecker
from bridge.app.ecm.grasp_and_place import GraspAndPlaceECM
from bridge.app.ecm.locate_object import LocateObjectECM
from bridge.app.ecm.navigate import NavigateECM

from aeros.providers.types import ProposedSkill

# --- minimal robot stubs for the v1 paths ----------------------------- #


@dataclass
class _FakePosition:
    x: float
    y: float
    z: float


@dataclass
class _FakeMoveResult:
    success: bool
    actual_position: _FakePosition
    duration: float = 0.0


@dataclass
class _FakeReleaseResult:
    success: bool


class _PlaceRobot:
    """Just enough surface for ``_PlaceV1`` to run end-to-end."""

    async def get_position(self) -> _FakePosition:
        return _FakePosition(0.3, 0.0, 0.4)

    async def move_to(self, position: _FakePosition) -> _FakeMoveResult:
        return _FakeMoveResult(success=True, actual_position=position)

    async def release(self) -> _FakeReleaseResult:
        return _FakeReleaseResult(success=True)


# --- helpers ---------------------------------------------------------- #


@pytest.fixture()
def checker() -> ContractChecker:
    return ContractChecker()


def _skill(skill_id: str, ecm_id: str) -> ProposedSkill:
    return ProposedSkill(skill_id=skill_id, ecm_id=ecm_id)


def _assert_postconditions_present(
    checker: ContractChecker, capability: str, response: dict[str, Any]
) -> None:
    view = checker.view(capability)
    assert view is not None, f"missing contract view for {capability}"
    missing = sorted(k for k in view.postconditions if k not in response)
    assert not missing, (
        f"{capability}: ECM response is missing contract-declared "
        f"postcondition keys {missing}; response keys = {sorted(response)}"
    )


# --- contract <-> ECM-response alignment assertions ------------------- #


@pytest.mark.asyncio
async def test_locate_object_v1_response_includes_contract_postconditions(
    checker: ContractChecker,
) -> None:
    ecm = LocateObjectECM(robot=None)
    response = await ecm.execute(
        skill=_skill("perception.locate_object", "PerceptionECM"),
        world_state={},
    )
    _assert_postconditions_present(checker, "perception.locate_object", response)


@pytest.mark.asyncio
async def test_navigate_v1_response_includes_contract_postconditions(
    checker: ContractChecker,
) -> None:
    ecm = NavigateECM(robot=None)
    response = await ecm.execute(
        skill=_skill("navigation.move_to", "NavigationECM"),
        world_state={},
    )
    _assert_postconditions_present(checker, "navigation.move_to", response)


@pytest.mark.asyncio
async def test_manipulation_place_v1_response_includes_contract_postconditions(
    checker: ContractChecker,
) -> None:
    # robot=None short-circuits to the grasp-shaped mock dict, which is not
    # the place response shape. Use a minimal stub so the v1 place path runs.
    ecm = GraspAndPlaceECM(robot=_PlaceRobot())
    response = await ecm.execute(
        skill=_skill("manipulation.place", "ManipulationECM"),
        world_state={},
    )
    _assert_postconditions_present(checker, "manipulation.place", response)
