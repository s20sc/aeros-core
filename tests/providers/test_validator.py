"""Tests for IntentValidator: JSON Schema + semantic validation."""

from __future__ import annotations

import uuid

import pytest

from aeros.providers.types import StructuredIntent
from aeros.providers.validator import IntentValidationError, IntentValidator


@pytest.fixture
def validator() -> IntentValidator:
    return IntentValidator()


def valid_raw() -> dict[str, object]:
    """Build a minimal valid raw intent dict."""
    return {
        "schema_version": "v1",
        "intent_id": str(uuid.uuid4()),
        "planner_id": "test-planner",
        "timestamp": "2024-01-01T00:00:00+00:00",
        "goal": {
            "description": "Pick up red block",
            "natural_language": "Pick up the red block",
            "priority": "normal",
        },
        "proposed_skills": [
            {"skill_id": "grasp", "ecm_id": "arm-ecm-01"},
        ],
        "context": {
            "session_id": str(uuid.uuid4()),
            "world_state_snapshot": {},
            "constraints": [],
        },
    }


# --- Happy path ---


def test_valid_intent_returns_model(validator: IntentValidator):
    result = validator.validate(valid_raw())
    assert isinstance(result, StructuredIntent)
    assert result.planner_id == "test-planner"


def test_valid_intent_multiple_skills(validator: IntentValidator):
    raw = valid_raw()
    raw["proposed_skills"] = [  # type: ignore[assignment]
        {"skill_id": "grasp", "ecm_id": "arm-ecm"},
        {"skill_id": "move", "ecm_id": "drive-ecm"},
    ]
    result = validator.validate(raw)
    assert len(result.proposed_skills) == 2


# --- Schema version ---


def test_unknown_schema_version_raises(validator: IntentValidator):
    raw = valid_raw()
    raw["schema_version"] = "v99"
    with pytest.raises(IntentValidationError, match="schema_version"):
        validator.validate(raw)


def test_missing_schema_version_raises(validator: IntentValidator):
    raw = valid_raw()
    del raw["schema_version"]
    with pytest.raises(IntentValidationError):
        validator.validate(raw)


# --- Missing required fields (JSON Schema) ---


def test_missing_planner_id_field_raises(validator: IntentValidator):
    raw = valid_raw()
    del raw["planner_id"]
    with pytest.raises(IntentValidationError):
        validator.validate(raw)


def test_missing_goal_raises(validator: IntentValidator):
    raw = valid_raw()
    del raw["goal"]
    with pytest.raises(IntentValidationError):
        validator.validate(raw)


def test_missing_proposed_skills_raises(validator: IntentValidator):
    raw = valid_raw()
    del raw["proposed_skills"]
    with pytest.raises(IntentValidationError):
        validator.validate(raw)


# --- Semantic checks ---


def test_empty_planner_id_raises(validator: IntentValidator):
    raw = valid_raw()
    raw["planner_id"] = "   "
    with pytest.raises(IntentValidationError, match="planner_id"):
        validator.validate(raw)


def test_empty_proposed_skills_list_raises(validator: IntentValidator):
    raw = valid_raw()
    raw["proposed_skills"] = []
    with pytest.raises(IntentValidationError):
        validator.validate(raw)


def test_duplicate_skill_id_raises(validator: IntentValidator):
    raw = valid_raw()
    raw["proposed_skills"] = [  # type: ignore[assignment]
        {"skill_id": "grasp", "ecm_id": "arm-ecm"},
        {"skill_id": "grasp", "ecm_id": "arm-ecm-02"},
    ]
    with pytest.raises(IntentValidationError, match="Duplicate"):
        validator.validate(raw)


# --- IntentValidationError attributes ---


def test_validation_error_carries_errors_list(validator: IntentValidator):
    raw = valid_raw()
    del raw["goal"]
    with pytest.raises(IntentValidationError) as exc_info:
        validator.validate(raw)
    err = exc_info.value
    assert isinstance(err.errors, list)


def test_validation_error_default_empty_list():
    err = IntentValidationError("bad")
    assert err.errors == []
