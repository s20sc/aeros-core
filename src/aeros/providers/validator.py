"""Intent validator: JSON Schema + semantic checks before Pydantic parsing."""

from __future__ import annotations

import json
import logging
from importlib.resources import files
from typing import Any

import jsonschema
import jsonschema.exceptions

from aeros.providers.types import StructuredIntent

logger = logging.getLogger(__name__)

_SCHEMA_PACKAGE = "aeros.providers.schemas"
_SCHEMA_FILE = "structured_intent.v1.json"

_schema_cache: dict[str, Any] | None = None


def _load_schema() -> dict[str, Any]:
    """Load and cache the JSON Schema from the package resources."""
    global _schema_cache
    if _schema_cache is None:
        schema_text = files(_SCHEMA_PACKAGE).joinpath(_SCHEMA_FILE).read_text(encoding="utf-8")
        _schema_cache = json.loads(schema_text)
    return _schema_cache


class IntentValidationError(Exception):
    """Raised when an intent fails JSON Schema or semantic validation."""

    def __init__(self, message: str, errors: list[Any] | None = None) -> None:
        super().__init__(message)
        self.errors = errors or []


class IntentValidator:
    """Validates raw intent dicts against the JSON Schema and semantic rules."""

    SUPPORTED_SCHEMA_VERSIONS = {"v1"}

    def validate(self, raw: dict[str, Any]) -> StructuredIntent:
        """Validate raw dict and return a parsed StructuredIntent.

        Raises IntentValidationError on any schema or semantic violation.
        """
        self._check_schema_version(raw)
        self._json_schema_validate(raw)
        self._semantic_validate(raw)
        return StructuredIntent.model_validate(raw)

    def _check_schema_version(self, raw: dict[str, Any]) -> None:
        """Reject unknown schema versions before further validation."""
        version = raw.get("schema_version")
        if version not in self.SUPPORTED_SCHEMA_VERSIONS:
            raise IntentValidationError(
                f"Unsupported schema_version: {version!r}. "
                f"Expected one of {sorted(self.SUPPORTED_SCHEMA_VERSIONS)}"
            )

    def _json_schema_validate(self, raw: dict[str, Any]) -> None:
        """Run jsonschema validation against the stored v1 schema."""
        schema = _load_schema()
        validator = jsonschema.Draft202012Validator(schema)
        errors = sorted(validator.iter_errors(raw), key=lambda e: str(e.path))
        if errors:
            messages = [e.message for e in errors]
            raise IntentValidationError(
                f"JSON Schema validation failed: {messages[0]}",
                errors=messages,
            )

    def _semantic_validate(self, raw: dict[str, Any]) -> None:
        """Apply semantic rules beyond what JSON Schema can express."""
        planner_id = raw.get("planner_id", "")
        if not planner_id or not planner_id.strip():
            raise IntentValidationError("planner_id must not be blank")

        skills: list[dict[str, Any]] = raw.get("proposed_skills", [])
        if not skills:
            raise IntentValidationError("proposed_skills must contain at least one skill")

        skill_ids = [s.get("skill_id", "") for s in skills]
        seen: set[str] = set()
        for sid in skill_ids:
            if sid in seen:
                raise IntentValidationError(f"Duplicate skill_id in proposed_skills: {sid!r}")
            seen.add(sid)
