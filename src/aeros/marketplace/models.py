"""Frozen dataclass data models for the AEROS Marketplace.

All monetary amounts use Decimal to avoid floating-point rounding errors.
All timestamps are ISO 8601 strings for simplicity and serialisability.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from aeros.marketplace.enums import (
    CertificationTier,
    ECMLicense,
    JobStatus,
    PricingType,
    TrustLevel,
)

# ---------------------------------------------------------------------------
# Hardware & Skill
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HardwareReqs:
    """Hardware requirements that a robot must satisfy to run an ECM package."""

    actuators: tuple[str, ...] = ()
    sensors: tuple[str, ...] = ()
    min_payload_kg: float = 0.0
    ros_distro: str = ""
    robot_models: tuple[str, ...] = ()


@dataclass(frozen=True)
class SkillSpec:
    """Specification for a single skill entry point within a package."""

    id: str
    entry: str  # dotted Python path, e.g. "my_pkg.skills.pick:run"
    timeout_seconds: int = 30
    risk_level: str = "LOW"  # LOW | MEDIUM | HIGH


# ---------------------------------------------------------------------------
# Pricing & Package
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PricingModel:
    """Pricing configuration for an ECM package."""

    type: PricingType = PricingType.FREE
    price_per_invocation: Decimal = Decimal("0.00")
    monthly_quota: int | None = None  # None means unlimited
    currency: str = "USD"


@dataclass(frozen=True)
class ECMPackage:
    """Full descriptor for a published ECM package in the marketplace registry."""

    package_id: str
    name: str
    version: str
    author: str
    license: ECMLicense
    tier: CertificationTier
    pricing: PricingModel
    hardware: HardwareReqs
    contract: dict[str, Any]  # JSON Schema of the capability contract
    skills: tuple[SkillSpec, ...] = ()
    published_at: str = ""  # ISO 8601
    checksum: str = ""  # SHA-256 hex digest
    yanked: bool = False


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SearchQuery:
    """Query parameters for marketplace package search."""

    text: str = ""
    capability_tags: tuple[str, ...] = ()
    hardware_filter: HardwareReqs | None = None
    license: ECMLicense | None = None
    tier: CertificationTier | None = None
    max_price: Decimal | None = None
    page: int = 1
    page_size: int = 20


@dataclass(frozen=True)
class SearchResult:
    """Paginated search result from the registry."""

    packages: tuple[ECMPackage, ...] = ()
    total: int = 0
    page: int = 1
    page_size: int = 20


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HardwareContext:
    """Snapshot of the robot's current hardware capabilities."""

    robot_model: str
    available_actuators: tuple[str, ...] = ()
    available_sensors: tuple[str, ...] = ()
    ros_distro: str = ""


@dataclass(frozen=True)
class RoutingConstraints:
    """Consumer-supplied constraints that influence package selection."""

    max_cost_per_call: Decimal | None = None
    preferred_version: str | None = None
    min_certification_tier: CertificationTier | None = None
    max_latency_hint_ms: int | None = None
    trust_level: TrustLevel = TrustLevel.MEDIUM


@dataclass(frozen=True)
class CapabilityRequest:
    """Incoming capability invocation request from a consumer."""

    request_id: str
    capability: str
    parameters: dict[str, Any]
    consumer_id: str
    hardware_context: HardwareContext
    constraints: RoutingConstraints


@dataclass(frozen=True)
class RoutingDecision:
    """Result of the multi-factor skill routing process."""

    request_id: str
    capability_query: str
    candidates: tuple[str, ...]  # package_ids considered
    selected: str | None  # package_id chosen, or None if no match
    reason: str
    latency_ms: float
    decided_at: str  # ISO 8601


# ---------------------------------------------------------------------------
# Certification
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CertificationStep:
    """Outcome of a single step in the certification pipeline."""

    name: str
    status: JobStatus
    message: str = ""
    duration_ms: float = 0.0


@dataclass(frozen=True)
class CertificationJob:
    """A running or completed certification pipeline execution."""

    job_id: str
    package_id: str
    version: str
    tier: CertificationTier
    status: JobStatus
    steps: tuple[CertificationStep, ...] = ()
    started_at: str = ""  # ISO 8601
    completed_at: str | None = None  # ISO 8601
    failure_reason: str | None = None


@dataclass(frozen=True)
class CertificationRecord:
    """Permanent record of a successful (or failed) certification decision."""

    package_id: str
    tier: CertificationTier
    passed: bool
    test_results: dict[str, Any] = field(default_factory=dict)
    reviewed_by: str | None = None
    certified_at: str = ""  # ISO 8601
    expires_at: str | None = None  # ISO 8601


# ---------------------------------------------------------------------------
# Gateway
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class APIKey:
    """Authentication credential issued to a marketplace consumer."""

    key_id: str
    consumer_id: str
    scopes: tuple[str, ...] = ()
    rate_limit_override: int | None = None  # requests/minute override
    expires_at: str | None = None  # ISO 8601
    created_at: str = ""  # ISO 8601


@dataclass(frozen=True)
class GatewayConfig:
    """Runtime configuration for the API Gateway."""

    rate_limit_per_minute: int = 60
    rate_limit_burst: int = 10
    max_request_body_bytes: int = 1_048_576  # 1 MiB
    require_auth: bool = True


@dataclass(frozen=True)
class GatewayRequest:
    """A capability invocation request arriving at the API Gateway."""

    request_id: str
    api_key_id: str
    consumer_id: str
    capability: str
    parameters: dict[str, Any]
    constraints: RoutingConstraints
    received_at: str  # ISO 8601


@dataclass(frozen=True)
class GatewayResponse:
    """Response returned to the consumer after routing and execution."""

    request_id: str
    routed_to_package_id: str | None
    result_data: dict[str, Any]
    billing_amount: Decimal
    trace_id: str
    latency_ms: float
    responded_at: str  # ISO 8601


@dataclass(frozen=True)
class GatewayAuditEntry:
    """Immutable audit log entry for a single gateway transaction."""

    request_id: str
    consumer_id: str
    capability: str
    routed_to: str | None  # package_id
    outcome: str  # "success" | "denied" | "error"
    denial_reason: str | None
    latency_ms: float
    timestamp: str  # ISO 8601


# ---------------------------------------------------------------------------
# Billing
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QuotaStatus:
    """Current quota consumption state for a consumer / package pair."""

    allowed: bool
    used: int
    limit: int | None  # None = unlimited
    resets_at: str  # ISO 8601
    reason: str = ""


@dataclass(frozen=True)
class BillingRecord:
    """A single billing charge event."""

    record_id: str
    package_id: str
    consumer_id: str
    amount: Decimal
    currency: str
    timestamp: str  # ISO 8601


@dataclass(frozen=True)
class UsageRecord:
    """Aggregated usage for a consumer / package pair over a billing period."""

    record_id: str
    package_id: str
    consumer_id: str
    invocation_count: int
    billed_amount: Decimal
    period_start: str  # ISO 8601
    period_end: str  # ISO 8601


@dataclass(frozen=True)
class MonthlyStatement:
    """Consumer-level billing statement for a calendar month."""

    consumer_id: str
    year: int
    month: int
    total_amount: Decimal
    currency: str
    records: tuple[UsageRecord, ...] = ()


# ---------------------------------------------------------------------------
# Analytics
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PackageStats:
    """Aggregated analytics for an ECM package over the past 30 days."""

    package_id: str
    invocations_30d: int
    p99_latency_ms: float
    failure_rate: float  # 0.0 – 1.0
    top_consumers: tuple[str, ...] = ()  # consumer_ids by invocation count
