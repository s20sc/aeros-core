"""Contracts submodule: ECM contract model, parsing, checking, and versioning."""

from __future__ import annotations

from aeros.governance.contracts.checker import (
    CheckResult,
    CompatibilityChecker,
    CompatibilityIssue,
)
from aeros.governance.contracts.model import (
    BehavioralAssumption,
    ECMContract,
    FunctionalSignature,
    PermissionBoundary,
    RecoverySemantics,
    ResourceRequirement,
    VersionCompatibility,
)
from aeros.governance.contracts.parser import ContractParser, ParseError
from aeros.governance.contracts.semver import SemverEngine, Version

__all__ = [
    "BehavioralAssumption",
    "CheckResult",
    "CompatibilityChecker",
    "CompatibilityIssue",
    "ContractParser",
    "ECMContract",
    "FunctionalSignature",
    "ParseError",
    "PermissionBoundary",
    "RecoverySemantics",
    "ResourceRequirement",
    "SemverEngine",
    "Version",
    "VersionCompatibility",
]
