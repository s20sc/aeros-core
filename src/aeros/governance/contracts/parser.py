"""ContractParser: parses YAML contract definitions into ECMContract objects."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

from aeros.governance.contracts.model import (
    BehavioralAssumption,
    ECMContract,
    FunctionalSignature,
    PermissionBoundary,
    RecoverySemantics,
    ResourceRequirement,
    VersionCompatibility,
)

logger = logging.getLogger(__name__)

# Valid string values for cpu and risk_level fields
_VALID_CPU_VALUES = frozenset({"low", "medium", "high"})
_VALID_RISK_LEVELS = frozenset({"low", "medium", "high", "critical"})


class ParseError(Exception):
    """Raised when a contract YAML cannot be parsed correctly.

    Carries the field path and optional line hint to help locate the error.
    """

    def __init__(self, message: str, field_path: str = "", line: int | None = None) -> None:
        super().__init__(message)
        self.field_path = field_path
        self.line = line

    def __str__(self) -> str:
        parts = [super().__str__()]
        if self.field_path:
            parts.append(f"field: {self.field_path}")
        if self.line is not None:
            parts.append(f"line: {self.line}")
        return " | ".join(parts)


def _require(data: dict[str, Any], key: str, parent: str = "") -> Any:
    """Return value for required key, raising ParseError if missing."""
    if key not in data:
        path = f"{parent}.{key}" if parent else key
        raise ParseError(f"Missing required field '{key}'", field_path=path)
    return data[key]


def _to_tuple(value: Any, field_path: str) -> tuple[str, ...]:
    """Convert a list or None to an immutable tuple of strings."""
    if value is None:
        return ()
    if not isinstance(value, list):
        raise ParseError(f"Expected list, got {type(value).__name__}", field_path=field_path)
    return tuple(str(item) for item in value)


def _to_str_dict(value: Any, field_path: str) -> dict[str, str]:
    """Convert a mapping to a dict[str, str], returning empty dict for None."""
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ParseError(f"Expected mapping, got {type(value).__name__}", field_path=field_path)
    return {str(k): str(v) for k, v in value.items()}


def _parse_functional(raw: dict[str, Any]) -> FunctionalSignature:
    """Build FunctionalSignature from raw YAML dict."""
    return FunctionalSignature(
        skills=_to_tuple(raw.get("skills"), "functional.skills"),
        inputs=_to_str_dict(raw.get("inputs"), "functional.inputs"),
        outputs=_to_str_dict(raw.get("outputs"), "functional.outputs"),
    )


def _parse_behavioral(raw: dict[str, Any]) -> BehavioralAssumption:
    """Build BehavioralAssumption from raw YAML dict."""
    return BehavioralAssumption(
        preconditions=_to_tuple(raw.get("preconditions"), "behavioral.preconditions"),
        postconditions=_to_tuple(raw.get("postconditions"), "behavioral.postconditions"),
        invariants=_to_tuple(raw.get("invariants"), "behavioral.invariants"),
    )


def _parse_resources(raw: dict[str, Any]) -> ResourceRequirement:
    """Build ResourceRequirement from raw YAML dict, validating cpu value."""
    cpu = str(raw.get("cpu", "low"))
    if cpu not in _VALID_CPU_VALUES:
        raise ParseError(
            f"Invalid cpu value '{cpu}', must be one of {sorted(_VALID_CPU_VALUES)}",
            field_path="resources.cpu",
        )
    memory_raw = raw.get("memory_mb", 256)
    try:
        memory_mb = int(memory_raw)
    except (TypeError, ValueError) as exc:
        raise ParseError(
            f"Invalid memory_mb value '{memory_raw}'", field_path="resources.memory_mb"
        ) from exc
    return ResourceRequirement(
        cpu=cpu,
        memory_mb=memory_mb,
        sensors=_to_tuple(raw.get("sensors"), "resources.sensors"),
        actuators=_to_tuple(raw.get("actuators"), "resources.actuators"),
        network=bool(raw.get("network", False)),
    )


def _parse_permissions(raw: dict[str, Any]) -> PermissionBoundary:
    """Build PermissionBoundary from raw YAML dict, validating risk_level."""
    risk_level = str(raw.get("risk_level", "low"))
    if risk_level not in _VALID_RISK_LEVELS:
        raise ParseError(
            f"Invalid risk_level '{risk_level}', must be one of {sorted(_VALID_RISK_LEVELS)}",
            field_path="permissions.risk_level",
        )
    return PermissionBoundary(
        allowed_ops=_to_tuple(raw.get("allowed_ops"), "permissions.allowed_ops"),
        denied_ops=_to_tuple(raw.get("denied_ops"), "permissions.denied_ops"),
        risk_level=risk_level,
        zones=_to_tuple(raw.get("zones"), "permissions.zones"),
    )


def _parse_recovery(raw: dict[str, Any]) -> RecoverySemantics:
    """Build RecoverySemantics from raw YAML dict."""
    return RecoverySemantics(
        failure_modes=_to_tuple(raw.get("failure_modes"), "recovery.failure_modes"),
        recovery_strategies=_to_tuple(
            raw.get("recovery_strategies"), "recovery.recovery_strategies"
        ),
        degradation_modes=_to_tuple(raw.get("degradation_modes"), "recovery.degradation_modes"),
    )


def _parse_compatibility(raw: dict[str, Any]) -> VersionCompatibility:
    """Build VersionCompatibility from raw YAML dict."""
    return VersionCompatibility(
        compatible_range=str(raw.get("compatible_range", ">=0.0.0")),
        breaking_changes=_to_tuple(raw.get("breaking_changes"), "compatibility.breaking_changes"),
        migration_notes=_to_tuple(raw.get("migration_notes"), "compatibility.migration_notes"),
    )


def _build_contract(data: dict[str, Any]) -> ECMContract:
    """Assemble an ECMContract from a parsed YAML dict."""
    name = str(_require(data, "name"))
    version = str(_require(data, "version"))

    functional_raw: dict[str, Any] = data.get("functional") or {}
    behavioral_raw: dict[str, Any] = data.get("behavioral") or {}
    resources_raw: dict[str, Any] = data.get("resources") or {}
    permissions_raw: dict[str, Any] = data.get("permissions") or {}
    recovery_raw: dict[str, Any] = data.get("recovery") or {}
    compatibility_raw: dict[str, Any] = data.get("compatibility") or {}

    return ECMContract(
        name=name,
        version=version,
        functional=_parse_functional(functional_raw),
        behavioral=_parse_behavioral(behavioral_raw),
        resources=_parse_resources(resources_raw),
        permissions=_parse_permissions(permissions_raw),
        recovery=_parse_recovery(recovery_raw),
        compatibility=_parse_compatibility(compatibility_raw),
    )


class ContractParser:
    """Parses YAML-based ECM contract definitions into ECMContract objects."""

    def parse(self, yaml_content: str) -> ECMContract:
        """Parse a YAML string into an ECMContract.

        Raises ParseError on missing required fields or type errors.
        """
        try:
            data: Any = yaml.safe_load(yaml_content)
        except yaml.YAMLError as exc:
            raise ParseError(f"YAML syntax error: {exc}") from exc

        if not isinstance(data, dict):
            raise ParseError("Contract must be a YAML mapping at the top level")

        contract = _build_contract(data)
        logger.debug("Parsed contract '%s' version %s", contract.name, contract.version)
        return contract

    def parse_file(self, path: Path) -> ECMContract:
        """Load and parse a YAML contract file from disk.

        Raises ParseError or OSError on failure.
        """
        logger.debug("Loading contract from %s", path)
        content = path.read_text(encoding="utf-8")
        return self.parse(content)
