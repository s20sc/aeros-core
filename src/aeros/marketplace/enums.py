"""Enumerations for the AEROS Marketplace."""

from __future__ import annotations

from enum import Enum


class ECMLicense(Enum):
    """License types for ECM packages."""

    APACHE_2 = "APACHE_2"
    MIT = "MIT"
    COMMERCIAL = "COMMERCIAL"
    PROPRIETARY = "PROPRIETARY"


class CertificationTier(Enum):
    """Certification quality tiers for ECM packages."""

    BASIC = "BASIC"
    STANDARD = "STANDARD"
    PREMIUM = "PREMIUM"


class PricingType(Enum):
    """Pricing models for ECM packages."""

    FREE = "FREE"
    PER_INVOCATION = "PER_INVOCATION"
    SUBSCRIPTION = "SUBSCRIPTION"


class JobStatus(Enum):
    """Lifecycle states of a certification job."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    PASSED = "PASSED"
    FAILED = "FAILED"
    AWAITING_REVIEW = "AWAITING_REVIEW"


class TrustLevel(Enum):
    """Consumer trust level used in routing decisions."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
