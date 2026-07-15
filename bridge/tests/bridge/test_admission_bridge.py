"""Tests for AdmissionEngine."""

from __future__ import annotations

import pytest

from bridge.app.aeros.admission import AdmissionEngine
from bridge.tests._helpers import make_intent


@pytest.fixture()
def engine() -> AdmissionEngine:
    return AdmissionEngine(registered_capabilities=["locate_object", "grasp_and_place", "navigate"])


@pytest.mark.asyncio
async def test_known_capabilities_admitted(engine: AdmissionEngine) -> None:
    """All capabilities present → admitted=True."""
    intent = make_intent(["locate_object", "grasp_and_place"])
    result = await engine.check(intent)

    assert result.admitted is True
    assert result.missing_capabilities == []


@pytest.mark.asyncio
async def test_unknown_capability_denied(engine: AdmissionEngine) -> None:
    """At least one unknown capability → admitted=False with missing list."""
    intent = make_intent(["locate_object", "laser_cutter"])
    result = await engine.check(intent)

    assert result.admitted is False
    assert "laser_cutter" in result.missing_capabilities


@pytest.mark.asyncio
async def test_empty_capabilities_denied(engine: AdmissionEngine) -> None:
    """Empty capabilities list → denied because nothing to execute."""
    intent = make_intent([])
    result = await engine.check(intent)

    assert result.admitted is False
    assert result.missing_capabilities == []


@pytest.mark.asyncio
async def test_multiple_missing_capabilities_all_listed(engine: AdmissionEngine) -> None:
    """All missing capabilities appear in the result."""
    intent = make_intent(["foo", "bar", "locate_object"])
    result = await engine.check(intent)

    assert result.admitted is False
    assert "foo" in result.missing_capabilities
    assert "bar" in result.missing_capabilities
    assert "locate_object" not in result.missing_capabilities
