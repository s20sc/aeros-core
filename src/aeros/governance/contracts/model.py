"""ECMContract: six-dimensional data model for Embodied Capability Modules."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class FunctionalSignature:
    """Declares skills, inputs, and outputs of the ECM."""

    skills: tuple[str, ...] = ()
    # name → type annotation string
    inputs: dict[str, str] = field(default_factory=dict)
    outputs: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class BehavioralAssumption:
    """Pre/post-conditions and invariants the ECM relies on."""

    preconditions: tuple[str, ...] = ()
    postconditions: tuple[str, ...] = ()
    invariants: tuple[str, ...] = ()


@dataclass(frozen=True)
class ResourceRequirement:
    """Hardware and network resources required by the ECM."""

    # "low" | "medium" | "high"
    cpu: str = "low"
    memory_mb: int = 256
    sensors: tuple[str, ...] = ()
    actuators: tuple[str, ...] = ()
    network: bool = False


@dataclass(frozen=True)
class PermissionBoundary:
    """Allowed and denied operations with associated risk level and zone list."""

    allowed_ops: tuple[str, ...] = ()
    denied_ops: tuple[str, ...] = ()
    # "low" | "medium" | "high" | "critical"
    risk_level: str = "low"
    zones: tuple[str, ...] = ()


@dataclass(frozen=True)
class RecoverySemantics:
    """Failure modes, recovery strategies, and degradation behavior."""

    failure_modes: tuple[str, ...] = ()
    recovery_strategies: tuple[str, ...] = ()
    degradation_modes: tuple[str, ...] = ()


@dataclass(frozen=True)
class VersionCompatibility:
    """Version range compatibility and breaking change annotations."""

    compatible_range: str = ">=0.0.0"
    breaking_changes: tuple[str, ...] = ()
    migration_notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class ECMContract:
    """Six-dimensional contract describing an Embodied Capability Module."""

    name: str
    version: str
    functional: FunctionalSignature = field(default_factory=FunctionalSignature)
    behavioral: BehavioralAssumption = field(default_factory=BehavioralAssumption)
    resources: ResourceRequirement = field(default_factory=ResourceRequirement)
    permissions: PermissionBoundary = field(default_factory=PermissionBoundary)
    recovery: RecoverySemantics = field(default_factory=RecoverySemantics)
    compatibility: VersionCompatibility = field(default_factory=VersionCompatibility)
