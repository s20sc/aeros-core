"""Tests for ContractChecker."""

from __future__ import annotations

import pytest

from bridge.app.aeros.contract import ContractChecker


@pytest.fixture()
def checker() -> ContractChecker:
    """ContractChecker using default contract directory (namespace-format capabilities)."""
    return ContractChecker()


@pytest.fixture()
def custom_checker() -> ContractChecker:
    """ContractChecker with an inline contract for isolated testing."""
    return ContractChecker(
        contracts={
            "test_capability": {
                "capability": "test_capability",
                "ecm_name": "TestECM",
                "contract_version": "1.0.0",
            }
        }
    )


@pytest.mark.asyncio
async def test_registered_capability_compatible(checker: ContractChecker) -> None:
    """A registered capability in namespace format must return compatible=True."""
    results = await checker.check(["manipulation.grasp"])

    assert len(results) == 1
    assert results[0].compatible is True
    assert results[0].capability == "manipulation.grasp"
    assert results[0].ecm_name == "ManipulationECM"


@pytest.mark.asyncio
async def test_unregistered_capability_incompatible(checker: ContractChecker) -> None:
    """An unregistered capability must return compatible=False."""
    results = await checker.check(["unknown_capability_xyz"])

    assert len(results) == 1
    assert results[0].compatible is False
    assert results[0].capability == "unknown_capability_xyz"


@pytest.mark.asyncio
async def test_multiple_capabilities_mixed(checker: ContractChecker) -> None:
    """When mixing known and unknown capabilities, each is checked independently."""
    results = await checker.check(["perception.locate_object", "laser_cutter"])

    by_cap = {r.capability: r for r in results}
    assert by_cap["perception.locate_object"].compatible is True
    assert by_cap["laser_cutter"].compatible is False


@pytest.mark.asyncio
async def test_empty_capability_list(checker: ContractChecker) -> None:
    """Empty capability list returns empty results."""
    results = await checker.check([])
    assert results == []


@pytest.mark.asyncio
async def test_custom_contract_compatible(custom_checker: ContractChecker) -> None:
    """Inline contract should be found and marked compatible."""
    results = await custom_checker.check(["test_capability"])

    assert results[0].compatible is True
    assert results[0].ecm_name == "TestECM"
