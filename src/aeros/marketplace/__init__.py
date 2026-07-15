"""AEROS Marketplace public API.

Import everything a caller needs from this single entry point:

    from aeros.marketplace import ECMPackage, SkillRouter, APIGateway
"""

from __future__ import annotations

# Key service classes
from aeros.marketplace.analytics import AnalyticsService
from aeros.marketplace.billing import BillingEngine
from aeros.marketplace.certification import CertificationPipeline

# Enumerations
from aeros.marketplace.enums import (
    CertificationTier,
    ECMLicense,
    JobStatus,
    PricingType,
    TrustLevel,
)
from aeros.marketplace.gateway import APIGateway, AuthService, RateLimiter

# Data models
from aeros.marketplace.models import (
    APIKey,
    BillingRecord,
    CapabilityRequest,
    CertificationJob,
    CertificationRecord,
    CertificationStep,
    ECMPackage,
    GatewayAuditEntry,
    GatewayConfig,
    GatewayRequest,
    GatewayResponse,
    HardwareContext,
    HardwareReqs,
    MonthlyStatement,
    PackageStats,
    PricingModel,
    QuotaStatus,
    RoutingConstraints,
    RoutingDecision,
    SearchQuery,
    SearchResult,
    SkillSpec,
    UsageRecord,
)
from aeros.marketplace.registry import ECMRegistry, InMemoryRegistry, RegistryStorage
from aeros.marketplace.routing import CapabilityIndex, SkillRouter

__all__ = [
    # Enums
    "CertificationTier",
    "ECMLicense",
    "JobStatus",
    "PricingType",
    "TrustLevel",
    # Models
    "APIKey",
    "BillingRecord",
    "CapabilityRequest",
    "CertificationJob",
    "CertificationRecord",
    "CertificationStep",
    "ECMPackage",
    "GatewayAuditEntry",
    "GatewayConfig",
    "GatewayRequest",
    "GatewayResponse",
    "HardwareContext",
    "HardwareReqs",
    "MonthlyStatement",
    "PackageStats",
    "PricingModel",
    "QuotaStatus",
    "RoutingConstraints",
    "RoutingDecision",
    "SearchQuery",
    "SearchResult",
    "SkillSpec",
    "UsageRecord",
    # Services
    "AnalyticsService",
    "APIGateway",
    "AuthService",
    "BillingEngine",
    "CapabilityIndex",
    "CertificationPipeline",
    "ECMRegistry",
    "InMemoryRegistry",
    "RateLimiter",
    "RegistryStorage",
    "SkillRouter",
]
