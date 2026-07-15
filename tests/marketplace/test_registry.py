"""Tests for the ECM Registry (publish, search, versioning, yank)."""

from __future__ import annotations

from decimal import Decimal

import pytest

from aeros.marketplace.enums import CertificationTier, ECMLicense, PricingType
from aeros.marketplace.models import (
    ECMPackage,
    HardwareReqs,
    PricingModel,
    SearchQuery,
)
from aeros.marketplace.registry import (
    DuplicateVersionError,
    ECMRegistry,
    _semver_key,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_package(
    package_id: str = "pkg-a",
    name: str = "Package A",
    version: str = "1.0.0",
    author: str = "alice",
    tier: CertificationTier = CertificationTier.BASIC,
    license: ECMLicense = ECMLicense.MIT,
    price: Decimal = Decimal("0.00"),
    pricing_type: PricingType = PricingType.FREE,
    hardware: HardwareReqs | None = None,
    contract: dict | None = None,
    checksum: str = "abc123",
    yanked: bool = False,
    published_at: str = "2026-01-01T00:00:00+00:00",
    monthly_quota: int | None = None,
) -> ECMPackage:
    return ECMPackage(
        package_id=package_id,
        name=name,
        version=version,
        author=author,
        license=license,
        tier=tier,
        pricing=PricingModel(
            type=pricing_type,
            price_per_invocation=price,
            monthly_quota=monthly_quota,
        ),
        hardware=hardware or HardwareReqs(),
        contract=contract or {"type": "object"},
        checksum=checksum,
        yanked=yanked,
        published_at=published_at,
    )


@pytest.fixture
def registry() -> ECMRegistry:
    return ECMRegistry()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestPublishAndGet:
    def test_publish_and_get_by_version(self, registry: ECMRegistry) -> None:
        """Published package can be retrieved by exact version."""
        pkg = _make_package()
        registry.publish(pkg)
        result = registry.get("pkg-a", "1.0.0")
        assert result is not None
        assert result.package_id == "pkg-a"
        assert result.version == "1.0.0"

    def test_get_returns_none_for_missing_package(self, registry: ECMRegistry) -> None:
        """get() returns None when package doesn't exist."""
        assert registry.get("nonexistent", "1.0.0") is None

    def test_get_latest_returns_highest_semver(self, registry: ECMRegistry) -> None:
        """get() without version returns the latest non-yanked version."""
        registry.publish(_make_package(version="1.0.0"))
        registry.publish(_make_package(version="2.0.0"))
        registry.publish(_make_package(version="1.5.0"))
        result = registry.get("pkg-a")
        assert result is not None
        assert result.version == "2.0.0"

    def test_publish_duplicate_same_checksum_allowed(self, registry: ECMRegistry) -> None:
        """Re-publishing same version+checksum is idempotent."""
        pkg = _make_package(checksum="same")
        registry.publish(pkg)
        registry.publish(pkg)  # Should not raise
        assert registry.get("pkg-a", "1.0.0") is not None

    def test_publish_duplicate_different_checksum_raises(self, registry: ECMRegistry) -> None:
        """Publishing same version with different checksum raises DuplicateVersionError."""
        registry.publish(_make_package(checksum="aaaa"))
        with pytest.raises(DuplicateVersionError):
            registry.publish(_make_package(checksum="bbbb"))

    def test_publish_multiple_packages(self, registry: ECMRegistry) -> None:
        """Multiple distinct packages can be published."""
        registry.publish(_make_package(package_id="pkg-a"))
        registry.publish(_make_package(package_id="pkg-b"))
        assert registry.get("pkg-a", "1.0.0") is not None
        assert registry.get("pkg-b", "1.0.0") is not None


class TestYank:
    def test_yank_marks_package_as_yanked(self, registry: ECMRegistry) -> None:
        """yank() sets yanked=True on the package."""
        registry.publish(_make_package())
        yanked = registry.yank("pkg-a", "1.0.0")
        assert yanked.yanked is True

    def test_yank_excludes_from_search(self, registry: ECMRegistry) -> None:
        """Yanked packages do not appear in search results."""
        registry.publish(_make_package(name="Package A"))
        registry.yank("pkg-a", "1.0.0")
        result = registry.search(SearchQuery(text="Package A"))
        assert result.total == 0

    def test_yank_nonexistent_raises(self, registry: ECMRegistry) -> None:
        """yanking a non-existent package raises KeyError."""
        with pytest.raises(KeyError):
            registry.yank("nonexistent", "1.0.0")

    def test_get_latest_skips_yanked(self, registry: ECMRegistry) -> None:
        """get_latest returns most recent non-yanked version."""
        registry.publish(_make_package(version="1.0.0", checksum="c1"))
        registry.publish(_make_package(version="2.0.0", checksum="c2"))
        registry.yank("pkg-a", "2.0.0")
        latest = registry.get_latest("pkg-a")
        assert latest is not None
        assert latest.version == "1.0.0"


class TestListVersions:
    def test_list_versions_sorted_semver(self, registry: ECMRegistry) -> None:
        """list_versions returns versions sorted by semver ascending."""
        registry.publish(_make_package(version="1.0.0", checksum="c1"))
        registry.publish(_make_package(version="10.0.0", checksum="c2"))
        registry.publish(_make_package(version="2.0.0", checksum="c3"))
        versions = registry.list_versions("pkg-a")
        assert versions == ["1.0.0", "2.0.0", "10.0.0"]

    def test_list_versions_excludes_yanked(self, registry: ECMRegistry) -> None:
        """list_versions excludes yanked versions."""
        registry.publish(_make_package(version="1.0.0", checksum="c1"))
        registry.publish(_make_package(version="2.0.0", checksum="c2"))
        registry.yank("pkg-a", "2.0.0")
        versions = registry.list_versions("pkg-a")
        assert "2.0.0" not in versions
        assert "1.0.0" in versions


class TestSearch:
    def test_search_by_text_name(self, registry: ECMRegistry) -> None:
        """Text search matches package name."""
        registry.publish(_make_package(package_id="pkg-a", name="Pick and Place"))
        registry.publish(_make_package(package_id="pkg-b", name="Navigation"))
        result = registry.search(SearchQuery(text="Pick"))
        assert result.total == 1
        assert result.packages[0].name == "Pick and Place"

    def test_search_by_text_case_insensitive(self, registry: ECMRegistry) -> None:
        """Text search is case-insensitive."""
        registry.publish(_make_package(name="Pick and Place"))
        result = registry.search(SearchQuery(text="pick and place"))
        assert result.total == 1

    def test_search_by_license(self, registry: ECMRegistry) -> None:
        """License filter narrows results."""
        registry.publish(_make_package(package_id="pkg-a", license=ECMLicense.MIT))
        registry.publish(_make_package(package_id="pkg-b", license=ECMLicense.APACHE_2))
        result = registry.search(SearchQuery(license=ECMLicense.MIT))
        assert result.total == 1
        assert result.packages[0].license == ECMLicense.MIT

    def test_search_by_tier(self, registry: ECMRegistry) -> None:
        """Tier filter narrows results."""
        registry.publish(_make_package(package_id="pkg-a", tier=CertificationTier.BASIC))
        registry.publish(_make_package(package_id="pkg-b", tier=CertificationTier.PREMIUM))
        result = registry.search(SearchQuery(tier=CertificationTier.PREMIUM))
        assert result.total == 1
        assert result.packages[0].tier == CertificationTier.PREMIUM

    def test_search_by_max_price(self, registry: ECMRegistry) -> None:
        """Price filter excludes packages over max_price."""
        registry.publish(
            _make_package(
                package_id="pkg-cheap",
                price=Decimal("0.10"),
                pricing_type=PricingType.PER_INVOCATION,
            )
        )
        registry.publish(
            _make_package(
                package_id="pkg-expensive",
                price=Decimal("1.00"),
                pricing_type=PricingType.PER_INVOCATION,
            )
        )
        result = registry.search(SearchQuery(max_price=Decimal("0.50")))
        assert result.total == 1
        assert result.packages[0].package_id == "pkg-cheap"

    def test_search_by_hardware_robot_model(self, registry: ECMRegistry) -> None:
        """Hardware filter matches robot model."""
        hw_ur5 = HardwareReqs(robot_models=("UR5",))
        hw_kuka = HardwareReqs(robot_models=("KUKA",))
        registry.publish(_make_package(package_id="pkg-ur5", hardware=hw_ur5))
        registry.publish(_make_package(package_id="pkg-kuka", hardware=hw_kuka))

        # Search with UR5 filter context — should return only UR5-compatible package
        result = registry.search(SearchQuery(hardware_filter=HardwareReqs(robot_models=("UR5",))))
        assert all(
            "ur5" in p.package_id or p.hardware.robot_models == ("UR5",) for p in result.packages
        )

    def test_search_returns_all_when_no_filters(self, registry: ECMRegistry) -> None:
        """Empty query returns all non-yanked packages."""
        registry.publish(_make_package(package_id="pkg-a"))
        registry.publish(_make_package(package_id="pkg-b"))
        result = registry.search(SearchQuery())
        assert result.total == 2

    def test_search_pagination(self, registry: ECMRegistry) -> None:
        """Pagination limits result page size."""
        for i in range(5):
            registry.publish(_make_package(package_id=f"pkg-{i}", checksum=f"c{i}"))
        result = registry.search(SearchQuery(page=1, page_size=3))
        assert len(result.packages) == 3
        assert result.total == 5

    def test_search_empty_when_all_yanked(self, registry: ECMRegistry) -> None:
        """Search returns nothing when all packages are yanked."""
        registry.publish(_make_package())
        registry.yank("pkg-a", "1.0.0")
        result = registry.search(SearchQuery())
        assert result.total == 0

    # ------------------------------------------------------------------
    # Regression tests for Regressiones
    # Hardware filter must check actuators and sensors, not only robot_model/ros_distro
    # ------------------------------------------------------------------

    def test_search_hardware_filter_excludes_incompatible_actuators(
        self, registry: ECMRegistry
    ) -> None:
        """Regression: package requiring a gripper is excluded when the filter
        context does not include a gripper actuator.
        """
        gripper_pkg = _make_package(
            package_id="gripper-pkg",
            hardware=HardwareReqs(actuators=("gripper",)),
        )
        basic_pkg = _make_package(package_id="basic-pkg", hardware=HardwareReqs())
        registry.publish(gripper_pkg)
        registry.publish(basic_pkg)

        # Filter specifies only "suction" — gripper requirement cannot be satisfied
        result = registry.search(SearchQuery(hardware_filter=HardwareReqs(actuators=("suction",))))
        returned_ids = {p.package_id for p in result.packages}
        assert "gripper-pkg" not in returned_ids
        assert "basic-pkg" in returned_ids

    def test_search_hardware_filter_excludes_incompatible_sensors(
        self, registry: ECMRegistry
    ) -> None:
        """Regression: package requiring a lidar sensor is excluded when the
        filter context specifies only camera sensors.
        """
        lidar_pkg = _make_package(
            package_id="lidar-pkg",
            hardware=HardwareReqs(sensors=("lidar",)),
        )
        camera_pkg = _make_package(
            package_id="camera-pkg",
            hardware=HardwareReqs(sensors=("camera",)),
        )
        registry.publish(lidar_pkg)
        registry.publish(camera_pkg)

        # Filter specifies only camera sensors — lidar requirement unmet
        result = registry.search(SearchQuery(hardware_filter=HardwareReqs(sensors=("camera",))))
        returned_ids = {p.package_id for p in result.packages}
        assert "lidar-pkg" not in returned_ids
        assert "camera-pkg" in returned_ids

    def test_search_hardware_filter_no_filter_returns_all(self, registry: ECMRegistry) -> None:
        """Regression: packages with actuator/sensor requirements are returned
        when no hardware_filter is specified (no implicit exclusion).
        """
        gripper_pkg = _make_package(
            package_id="gripper-pkg",
            hardware=HardwareReqs(actuators=("gripper",), sensors=("camera",)),
        )
        registry.publish(gripper_pkg)
        result = registry.search(SearchQuery())  # no hardware filter
        assert result.total == 1
        assert result.packages[0].package_id == "gripper-pkg"


class TestSemverKey:
    def test_semver_key_ordering(self) -> None:
        """_semver_key produces correct sort ordering."""
        versions = ["2.0.0", "1.0.0", "10.0.0", "1.10.0"]
        sorted_v = sorted(versions, key=_semver_key)
        assert sorted_v == ["1.0.0", "1.10.0", "2.0.0", "10.0.0"]
