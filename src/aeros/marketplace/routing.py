"""Skill Routing — multi-factor scoring to select the best ECM package.

Given a CapabilityRequest, the router finds candidate packages from the
CapabilityIndex and ranks them by hardware compatibility, cost, certification
tier, latency hint, and trust level, then returns a RoutingDecision.
"""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal

from aeros.marketplace.enums import CertificationTier, TrustLevel
from aeros.marketplace.models import (
    CapabilityRequest,
    ECMPackage,
    HardwareContext,
    RoutingDecision,
)


class NoCapabilityAvailableError(Exception):
    """Raised when no package satisfies the capability request constraints."""


# Tier ordering for score comparisons
_TIER_ORDER: dict[CertificationTier, int] = {
    CertificationTier.BASIC: 0,
    CertificationTier.STANDARD: 1,
    CertificationTier.PREMIUM: 2,
}

_TRUST_MIN_TIER: dict[TrustLevel, CertificationTier] = {
    TrustLevel.LOW: CertificationTier.BASIC,
    TrustLevel.MEDIUM: CertificationTier.BASIC,
    TrustLevel.HIGH: CertificationTier.BASIC,
}


class CapabilityIndex:
    """Inverted index mapping capability tags to registered ECM packages.

    Packages are registered here after passing the registry publish step.
    The index supports fast lookup without full-table scans.
    """

    def __init__(self) -> None:
        # Maps capability tag -> set of package_ids
        self._index: dict[str, set[str]] = {}
        # Maps package_id -> ECMPackage
        self._packages: dict[str, ECMPackage] = {}

    def register(self, package: ECMPackage, capabilities: list[str]) -> None:
        """Add a package to the index under the given capability tags."""
        self._packages[package.package_id] = package
        for cap in capabilities:
            self._index.setdefault(cap, set()).add(package.package_id)

    def deregister(self, package_id: str) -> None:
        """Remove a package from the index entirely."""
        self._packages.pop(package_id, None)
        for ids in self._index.values():
            ids.discard(package_id)

    def lookup(self, capability: str) -> list[ECMPackage]:
        """Return all non-yanked packages that advertise the given capability."""
        ids = self._index.get(capability, set())
        return [
            self._packages[pid]
            for pid in ids
            if pid in self._packages and not self._packages[pid].yanked
        ]

    def all_packages(self) -> list[ECMPackage]:
        """Return every registered package (yanked or not)."""
        return list(self._packages.values())

    def build(self, packages: list[ECMPackage]) -> None:
        """Build the index from a list of packages.

        Uses package_id as the capability tag for simple indexing.
        Also indexes by skills if available.
        """
        self._index.clear()
        self._packages.clear()
        for pkg in packages:
            caps = [pkg.package_id]
            # Index by skill ids as capability tags
            for skill in pkg.skills:
                caps.append(skill.id)
            self.register(pkg, caps)

    def candidates(self, capability: str, hardware_context: HardwareContext) -> list[ECMPackage]:
        """Return packages matching the capability, filtered by hardware context."""
        pkgs = self.lookup(capability)
        result = []
        for pkg in pkgs:
            req = pkg.hardware
            # Check robot model compatibility
            if req.robot_models and hardware_context.robot_model not in req.robot_models:
                continue
            # Check ROS distro compatibility
            if (
                req.ros_distro
                and hardware_context.ros_distro
                and req.ros_distro != hardware_context.ros_distro
            ):
                continue
            result.append(pkg)
        return result


class SkillRouter:
    """Multi-factor skill router that selects the optimal ECM package.

    Scoring weights:
    - Certification tier:  0.35
    - Freshness/recency:   0.20
    - Cost (inverse):      0.20
    - Latency hint:        0.15
    - Trust level:         0.10
    Total:                 1.00
    """

    def __init__(self, index: CapabilityIndex | None = None) -> None:
        self._index = index or CapabilityIndex()

    def route(self, request: CapabilityRequest) -> RoutingDecision:
        """Select the best matching package for the capability request.

        Raises NoCapabilityAvailableError if no candidates pass hard constraints.
        """
        import time

        start = time.monotonic()

        # Get candidates from index; only packages indexed under this capability.
        # Falling back to all_packages() would bypass capability membership checks
        # and could route to a package that never advertised this capability.
        all_candidates = self._index.lookup(request.capability)

        candidate_ids = tuple(pkg.package_id for pkg in all_candidates)

        # Apply hard constraints and score
        scored: list[tuple[float, ECMPackage]] = []
        for pkg in all_candidates:
            if not self._passes_hard_constraints(pkg, request):
                continue
            score = self._score(pkg, request)
            scored.append((score, pkg))

        latency_ms = (time.monotonic() - start) * 1000

        if not scored:
            raise NoCapabilityAvailableError(
                f"No package available for capability '{request.capability}' "
                f"that satisfies the given constraints."
            )

        # Select highest score
        scored.sort(key=lambda x: x[0], reverse=True)
        best_score, best_pkg = scored[0]

        return RoutingDecision(
            request_id=request.request_id,
            capability_query=request.capability,
            candidates=candidate_ids,
            selected=best_pkg.package_id,
            reason=f"Selected {best_pkg.package_id}@{best_pkg.version} with score {best_score:.3f}",
            latency_ms=latency_ms,
            decided_at=self._now_iso(),
        )

    def _score(self, pkg: ECMPackage, request: CapabilityRequest) -> float:
        """Compute total weighted score for a package against a request."""
        tier_score = self._score_tier(pkg, request) * 0.35
        freshness_score = self._score_freshness(pkg) * 0.20
        cost_score = self._score_cost(pkg, request) * 0.20
        latency_score = self._score_latency(pkg, request) * 0.15
        trust_score = self._score_trust(pkg, request) * 0.10
        return tier_score + freshness_score + cost_score + latency_score + trust_score

    # ------------------------------------------------------------------
    # Scoring helpers
    # ------------------------------------------------------------------

    def _score_hardware(self, package: ECMPackage, request: CapabilityRequest) -> float:
        """Return 0-1 score based on hardware requirement compatibility."""
        hw = request.hardware_context
        req = package.hardware
        score = 1.0
        # Deduct for missing actuators
        if req.actuators:
            missing = set(req.actuators) - set(hw.available_actuators)
            score -= 0.3 * (len(missing) / len(req.actuators))
        # Deduct for missing sensors
        if req.sensors:
            missing = set(req.sensors) - set(hw.available_sensors)
            score -= 0.3 * (len(missing) / len(req.sensors))
        return max(0.0, score)

    def _score_freshness(self, package: ECMPackage) -> float:
        """Return 0-1 score based on recency of published_at timestamp."""
        if not package.published_at:
            return 0.5
        try:
            published = datetime.fromisoformat(package.published_at.replace("Z", "+00:00"))
            now = datetime.now(UTC)
            age_days = (now - published).days
            # Score decays: full score for <30 days, 0 for >365 days
            return max(0.0, 1.0 - age_days / 365.0)
        except (ValueError, TypeError):
            return 0.5

    def _score_tier(self, package: ECMPackage, request: CapabilityRequest) -> float:
        """Return 0-1 score; higher certified tiers score better."""
        tier_val = _TIER_ORDER.get(package.tier, 0)
        return tier_val / 2.0  # Normalize: BASIC=0, STANDARD=0.5, PREMIUM=1.0

    def _score_cost(self, package: ECMPackage, request: CapabilityRequest) -> float:
        """Return 0-1 score; cheaper packages score higher, free = full score."""
        if package.pricing.price_per_invocation == Decimal("0"):
            return 1.0
        max_cost = request.constraints.max_cost_per_call
        if max_cost is None or max_cost <= Decimal("0"):
            # No cost limit, score based on price (lower is better)
            price = float(package.pricing.price_per_invocation)
            return max(0.0, 1.0 - min(price, 1.0))
        # Score as fraction of remaining budget
        price = float(package.pricing.price_per_invocation)
        limit = float(max_cost)
        if price >= limit:
            return 0.0
        return 1.0 - (price / limit)

    def _score_trust(self, package: ECMPackage, request: CapabilityRequest) -> float:
        """Return 0-1 score based on consumer trust level vs package tier."""
        trust = request.constraints.trust_level
        pkg_tier = _TIER_ORDER.get(package.tier, 0)
        if trust == TrustLevel.HIGH:
            return 1.0
        elif trust == TrustLevel.MEDIUM:
            return 0.6 + pkg_tier * 0.1
        else:  # LOW
            return 0.3 + pkg_tier * 0.1

    def _score_latency(self, package: ECMPackage, request: CapabilityRequest) -> float:
        """Return 0-1 score based on skill timeout vs max_latency_hint_ms."""
        hint = request.constraints.max_latency_hint_ms
        if hint is None:
            return 0.5  # No preference
        # Use first skill's timeout as latency proxy
        if package.skills:
            pkg_latency_ms = package.skills[0].timeout_seconds * 1000
        else:
            pkg_latency_ms = 30_000  # Default 30s
        if pkg_latency_ms <= hint:
            return 1.0
        return max(0.0, 1.0 - (pkg_latency_ms - hint) / hint)

    def _passes_hard_constraints(self, package: ECMPackage, request: CapabilityRequest) -> bool:
        """Return False if the package violates any non-negotiable constraint."""
        constraints = request.constraints
        hw = request.hardware_context
        req = package.hardware

        # Hardware: actuator requirements
        if req.actuators:
            if not set(req.actuators).issubset(set(hw.available_actuators)):
                return False

        # Hardware: sensor requirements
        if req.sensors:
            if not set(req.sensors).issubset(set(hw.available_sensors)):
                return False

        # Hardware: robot model
        if req.robot_models and hw.robot_model not in req.robot_models:
            return False

        # Hardware: ROS distro
        if req.ros_distro and hw.ros_distro and req.ros_distro != hw.ros_distro:
            return False

        # Cost constraint
        if constraints.max_cost_per_call is not None:
            if package.pricing.price_per_invocation > constraints.max_cost_per_call:
                return False

        # Certification tier constraint
        if constraints.min_certification_tier is not None:
            min_tier = _TIER_ORDER.get(constraints.min_certification_tier, 0)
            pkg_tier = _TIER_ORDER.get(package.tier, 0)
            if pkg_tier < min_tier:
                return False

        # Version preference (must satisfy if specified)
        if constraints.preferred_version is not None:
            if package.version != constraints.preferred_version:
                return False

        # Yanked packages are excluded
        if package.yanked:
            return False

        return True

    @staticmethod
    def _now_iso() -> str:
        """Return the current UTC time as an ISO 8601 string."""
        return datetime.now(UTC).isoformat()
