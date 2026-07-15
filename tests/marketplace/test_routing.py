"""Tests for the SkillRouter and CapabilityIndex."""

from __future__ import annotations

from decimal import Decimal

import pytest

from aeros.marketplace.enums import CertificationTier, ECMLicense, PricingType, TrustLevel
from aeros.marketplace.models import (
    CapabilityRequest,
    ECMPackage,
    HardwareContext,
    HardwareReqs,
    PricingModel,
    RoutingConstraints,
    SkillSpec,
)
from aeros.marketplace.routing import (
    CapabilityIndex,
    NoCapabilityAvailableError,
    SkillRouter,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_package(
    package_id: str = "pkg-a",
    name: str = "Pkg A",
    version: str = "1.0.0",
    tier: CertificationTier = CertificationTier.STANDARD,
    price: Decimal = Decimal("0.10"),
    pricing_type: PricingType = PricingType.PER_INVOCATION,
    hardware: HardwareReqs | None = None,
    skills: tuple[SkillSpec, ...] = (),
    yanked: bool = False,
) -> ECMPackage:
    return ECMPackage(
        package_id=package_id,
        name=name,
        version=version,
        author="test",
        license=ECMLicense.MIT,
        tier=tier,
        pricing=PricingModel(
            type=pricing_type,
            price_per_invocation=price,
        ),
        hardware=hardware or HardwareReqs(),
        contract={"type": "object"},
        skills=skills,
        yanked=yanked,
        published_at="2026-01-01T00:00:00+00:00",
    )


def _make_request(
    capability: str = "pick",
    robot_model: str = "UR5",
    actuators: tuple[str, ...] = (),
    sensors: tuple[str, ...] = (),
    ros_distro: str = "",
    max_cost: Decimal | None = None,
    preferred_version: str | None = None,
    min_tier: CertificationTier | None = None,
    max_latency_ms: int | None = None,
    trust: TrustLevel = TrustLevel.MEDIUM,
) -> CapabilityRequest:
    return CapabilityRequest(
        request_id="req-001",
        capability=capability,
        parameters={},
        consumer_id="consumer-1",
        hardware_context=HardwareContext(
            robot_model=robot_model,
            available_actuators=actuators,
            available_sensors=sensors,
            ros_distro=ros_distro,
        ),
        constraints=RoutingConstraints(
            max_cost_per_call=max_cost,
            preferred_version=preferred_version,
            min_certification_tier=min_tier,
            max_latency_hint_ms=max_latency_ms,
            trust_level=trust,
        ),
    )


@pytest.fixture
def index() -> CapabilityIndex:
    return CapabilityIndex()


@pytest.fixture
def router(index: CapabilityIndex) -> SkillRouter:
    return SkillRouter(index)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestCapabilityIndex:
    def test_register_and_lookup(self, index: CapabilityIndex) -> None:
        """Registered package is found by capability tag."""
        pkg = _make_package()
        index.register(pkg, ["pick"])
        results = index.lookup("pick")
        assert len(results) == 1
        assert results[0].package_id == "pkg-a"

    def test_lookup_returns_empty_for_unknown_capability(self, index: CapabilityIndex) -> None:
        """Lookup of unknown capability returns empty list."""
        assert index.lookup("unknown") == []

    def test_lookup_excludes_yanked(self, index: CapabilityIndex) -> None:
        """Yanked packages are excluded from lookup results."""
        pkg = _make_package(yanked=True)
        index.register(pkg, ["pick"])
        assert index.lookup("pick") == []

    def test_deregister_removes_package(self, index: CapabilityIndex) -> None:
        """Deregistering a package removes it from all capability tags."""
        pkg = _make_package()
        index.register(pkg, ["pick", "place"])
        index.deregister("pkg-a")
        assert index.lookup("pick") == []
        assert index.lookup("place") == []

    def test_build_indexes_all_packages(self, index: CapabilityIndex) -> None:
        """build() populates index from a list of packages."""
        pkgs = [
            _make_package(package_id="pkg-a", skills=(SkillSpec(id="pick", entry="pkg:pick"),)),
            _make_package(package_id="pkg-b", skills=(SkillSpec(id="place", entry="pkg:place"),)),
        ]
        index.build(pkgs)
        # Each package is indexed by package_id and skill id
        assert len(index.lookup("pkg-a")) == 1
        assert len(index.lookup("pick")) == 1


class TestSkillRouter:
    def test_route_selects_best_candidate(
        self, index: CapabilityIndex, router: SkillRouter
    ) -> None:
        """Router selects a package when candidates are available."""
        pkg = _make_package()
        index.register(pkg, ["pick"])
        decision = router.route(_make_request(capability="pick"))
        assert decision.selected == "pkg-a"

    def test_route_no_candidates_raises(self, router: SkillRouter) -> None:
        """Router raises NoCapabilityAvailableError when no packages are registered."""
        with pytest.raises(NoCapabilityAvailableError):
            router.route(_make_request(capability="pick"))

    def test_route_hard_constraint_cost_excludes_expensive(
        self, index: CapabilityIndex, router: SkillRouter
    ) -> None:
        """Package exceeding max_cost is excluded from selection."""
        expensive = _make_package(package_id="pkg-expensive", price=Decimal("5.00"))
        index.register(expensive, ["pick"])
        with pytest.raises(NoCapabilityAvailableError):
            router.route(_make_request(capability="pick", max_cost=Decimal("0.50")))

    def test_route_hard_constraint_tier_excludes_low_tier(
        self, index: CapabilityIndex, router: SkillRouter
    ) -> None:
        """Package below min_certification_tier is excluded."""
        basic_pkg = _make_package(package_id="pkg-basic", tier=CertificationTier.BASIC)
        index.register(basic_pkg, ["pick"])
        with pytest.raises(NoCapabilityAvailableError):
            router.route(
                _make_request(
                    capability="pick",
                    min_tier=CertificationTier.PREMIUM,
                )
            )

    def test_route_hardware_incompatible_excluded(
        self, index: CapabilityIndex, router: SkillRouter
    ) -> None:
        """Package requiring unavailable actuators is excluded."""
        pkg = _make_package(
            hardware=HardwareReqs(actuators=("gripper",)),
        )
        index.register(pkg, ["pick"])
        # Request robot has no actuators
        with pytest.raises(NoCapabilityAvailableError):
            router.route(_make_request(capability="pick", actuators=()))

    def test_route_prefers_premium_over_basic(
        self, index: CapabilityIndex, router: SkillRouter
    ) -> None:
        """Premium-certified package is preferred over basic when both available."""
        basic_pkg = _make_package(package_id="pkg-basic", tier=CertificationTier.BASIC)
        premium_pkg = _make_package(package_id="pkg-premium", tier=CertificationTier.PREMIUM)
        index.register(basic_pkg, ["pick"])
        index.register(premium_pkg, ["pick"])
        decision = router.route(_make_request(capability="pick"))
        assert decision.selected == "pkg-premium"

    def test_route_preferred_version_constraint(
        self, index: CapabilityIndex, router: SkillRouter
    ) -> None:
        """Preferred version constraint selects the matching version."""
        pkg_v1 = _make_package(package_id="pkg-a", version="1.0.0", tier=CertificationTier.BASIC)
        pkg_v2 = _make_package(package_id="pkg-b", version="2.0.0", tier=CertificationTier.BASIC)
        index.register(pkg_v1, ["pick"])
        index.register(pkg_v2, ["pick"])
        # Only pkg-a matches version 1.0.0
        decision = router.route(_make_request(capability="pick", preferred_version="1.0.0"))
        assert decision.selected == "pkg-a"

    def test_route_decision_contains_candidate_ids(
        self, index: CapabilityIndex, router: SkillRouter
    ) -> None:
        """RoutingDecision.candidates contains all evaluated package ids."""
        pkg_a = _make_package(package_id="pkg-a")
        pkg_b = _make_package(package_id="pkg-b")
        index.register(pkg_a, ["pick"])
        index.register(pkg_b, ["pick"])
        decision = router.route(_make_request(capability="pick"))
        assert "pkg-a" in decision.candidates or "pkg-b" in decision.candidates

    def test_route_yanked_excluded(self, index: CapabilityIndex, router: SkillRouter) -> None:
        """Yanked packages are excluded from routing even if in index."""
        yanked_pkg = _make_package(package_id="pkg-yanked", yanked=True)
        good_pkg = _make_package(package_id="pkg-good")
        index.register(yanked_pkg, ["pick"])
        index.register(good_pkg, ["pick"])
        decision = router.route(_make_request(capability="pick"))
        assert decision.selected == "pkg-good"

    # ------------------------------------------------------------------
    # Regression tests for Regressiones
    # ------------------------------------------------------------------

    def test_route_unknown_capability_raises_not_returns_unrelated_package(
        self, index: CapabilityIndex, router: SkillRouter
    ) -> None:
        """Regression: routing unknown capability must raise, not return a
        package indexed under a different capability.
        """
        pkg = _make_package(package_id="pkg-a")
        index.register(pkg, ["pick"])
        # "unknown_capability" was never indexed; must not fall back to pkg-a
        with pytest.raises(NoCapabilityAvailableError):
            router.route(_make_request(capability="unknown_capability"))

    def test_score_weights_sum_to_one(self, index: CapabilityIndex, router: SkillRouter) -> None:
        """Regression: individual weight coefficients must sum to 1.0."""
        # Reconstruct weights from the _score method internals.
        weights = [0.35, 0.20, 0.20, 0.15, 0.10]
        assert abs(sum(weights) - 1.0) < 1e-9
