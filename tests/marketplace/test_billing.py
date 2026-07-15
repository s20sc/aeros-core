"""Tests for the BillingEngine."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal

import pytest

from aeros.marketplace.billing import BillingEngine
from aeros.marketplace.enums import CertificationTier, ECMLicense, PricingType
from aeros.marketplace.models import ECMPackage, HardwareReqs, PricingModel

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_package(
    package_id: str = "pkg-a",
    pricing_type: PricingType = PricingType.PER_INVOCATION,
    price: Decimal = Decimal("0.50"),
    monthly_quota: int | None = None,
    currency: str = "USD",
) -> ECMPackage:
    return ECMPackage(
        package_id=package_id,
        name="Package A",
        version="1.0.0",
        author="alice",
        license=ECMLicense.MIT,
        tier=CertificationTier.BASIC,
        pricing=PricingModel(
            type=pricing_type,
            price_per_invocation=price,
            monthly_quota=monthly_quota,
            currency=currency,
        ),
        hardware=HardwareReqs(),
        contract={"type": "object"},
        published_at="2026-01-01T00:00:00+00:00",
    )


def _current_statement(engine: BillingEngine, consumer_id: str):
    now = datetime.now(UTC)
    return engine.generate_statement(consumer_id, now.year, now.month)


@pytest.fixture
def engine() -> BillingEngine:
    return BillingEngine()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestRecordInvocation:
    def test_record_paid_invocation(self, engine: BillingEngine) -> None:
        """Paid invocation creates a BillingRecord with correct amount."""
        pkg = _make_package(price=Decimal("1.00"))
        record = engine.record_invocation("consumer-1", pkg)
        assert record.amount == Decimal("1.00")
        assert record.consumer_id == "consumer-1"
        assert record.package_id == "pkg-a"

    def test_record_free_invocation_returns_none(self, engine: BillingEngine) -> None:
        """Free package invocation returns None — no billing record is created."""
        pkg = _make_package(pricing_type=PricingType.FREE, price=Decimal("0.00"))
        result = engine.record_invocation("consumer-1", pkg)
        assert result is None

    def test_record_subscription_invocation_zero_amount(self, engine: BillingEngine) -> None:
        """Subscription package has no per-invocation charge."""
        pkg = _make_package(pricing_type=PricingType.SUBSCRIPTION, price=Decimal("9.99"))
        record = engine.record_invocation("consumer-1", pkg)
        assert record.amount == Decimal("0.00")

    def test_multiple_invocations_accumulated(self, engine: BillingEngine) -> None:
        """Multiple invocations accumulate correctly."""
        pkg = _make_package(price=Decimal("0.10"))
        for _ in range(3):
            engine.record_invocation("consumer-1", pkg)
        total = engine.total_billed("consumer-1")
        assert total == Decimal("0.30")


class TestCheckQuota:
    def test_unlimited_quota_always_allowed(self, engine: BillingEngine) -> None:
        """Package with no monthly_quota is always allowed."""
        pkg = _make_package(monthly_quota=None)
        status = engine.check_quota("consumer-1", pkg)
        assert status.allowed is True
        assert status.limit is None

    def test_within_quota_allowed(self, engine: BillingEngine) -> None:
        """Consumer within quota limit is allowed."""
        pkg = _make_package(monthly_quota=10)
        for _ in range(5):
            engine.record_invocation("consumer-1", pkg)
        status = engine.check_quota("consumer-1", pkg)
        assert status.allowed is True
        assert status.used == 5

    def test_quota_exceeded_blocked(self, engine: BillingEngine) -> None:
        """Consumer exceeding quota is blocked."""
        pkg = _make_package(monthly_quota=3)
        for _ in range(3):
            engine.record_invocation("consumer-1", pkg)
        status = engine.check_quota("consumer-1", pkg)
        assert status.allowed is False
        assert status.used == 3

    def test_quota_not_consumed_by_check(self, engine: BillingEngine) -> None:
        """check_quota does not consume a quota unit."""
        pkg = _make_package(monthly_quota=1)
        status = engine.check_quota("consumer-1", pkg)
        assert status.used == 0
        assert status.allowed is True

    def test_different_consumers_independent_quota(self, engine: BillingEngine) -> None:
        """Different consumers have independent quota tracking."""
        pkg = _make_package(monthly_quota=2)
        engine.record_invocation("consumer-1", pkg)
        engine.record_invocation("consumer-1", pkg)
        status1 = engine.check_quota("consumer-1", pkg)
        status2 = engine.check_quota("consumer-2", pkg)
        assert status1.allowed is False
        assert status2.allowed is True


class TestMonthlyStatement:
    def test_monthly_statement_aggregates_charges(self, engine: BillingEngine) -> None:
        """Monthly statement totals all charges for the month."""
        pkg = _make_package(price=Decimal("0.25"))
        for _ in range(4):
            engine.record_invocation("consumer-1", pkg)
        statement = _current_statement(engine, "consumer-1")
        now = datetime.now(UTC)
        assert statement.consumer_id == "consumer-1"
        assert statement.year == now.year
        assert statement.month == now.month
        assert statement.total_amount == Decimal("1.00")

    def test_monthly_statement_empty_for_no_usage(self, engine: BillingEngine) -> None:
        """Statement for consumer with no usage has zero total."""
        statement = engine.generate_statement("new-consumer", 2026, 4)
        assert statement.total_amount == Decimal("0.00")
        assert len(statement.records) == 0

    def test_monthly_statement_includes_usage_records(self, engine: BillingEngine) -> None:
        """Monthly statement includes UsageRecord entries per package."""
        pkg_a = _make_package(package_id="pkg-a", price=Decimal("0.10"))
        pkg_b = _make_package(package_id="pkg-b", price=Decimal("0.20"))
        engine.record_invocation("consumer-1", pkg_a)
        engine.record_invocation("consumer-1", pkg_b)
        statement = _current_statement(engine, "consumer-1")
        assert len(statement.records) == 2
        pkg_ids = {r.package_id for r in statement.records}
        assert "pkg-a" in pkg_ids
        assert "pkg-b" in pkg_ids


class TestFreeTierBilling:
    """Regression: Free tier must not produce billing records."""

    def test_free_invocation_returns_none(self, engine: BillingEngine) -> None:
        """record_invocation returns None for FREE packages."""
        pkg = _make_package(pricing_type=PricingType.FREE, price=Decimal("0.00"))
        result = engine.record_invocation("consumer-1", pkg)
        assert result is None

    def test_free_invocation_no_charges_stored(self, engine: BillingEngine) -> None:
        """FREE invocations never appear in the charges store."""
        pkg = _make_package(pricing_type=PricingType.FREE, price=Decimal("0.00"))
        engine.record_invocation("consumer-1", pkg)
        # No billing record in charges dict
        key = ("consumer-1", pkg.package_id)
        assert key not in engine._charges

    def test_free_package_absent_from_monthly_statement(self, engine: BillingEngine) -> None:
        """Monthly statement contains no records for FREE packages."""
        free_pkg = _make_package(
            package_id="free-pkg", pricing_type=PricingType.FREE, price=Decimal("0.00")
        )
        engine.record_invocation("consumer-1", free_pkg)
        statement = engine.generate_statement("consumer-1", 2026, 4)
        assert statement.total_amount == Decimal("0.00")
        assert len(statement.records) == 0

    def test_free_invocation_still_increments_usage_count(self, engine: BillingEngine) -> None:
        """Quota enforcement still counts FREE invocations even without a billing record."""
        pkg = _make_package(pricing_type=PricingType.FREE, price=Decimal("0.00"), monthly_quota=5)
        for _ in range(3):
            engine.record_invocation("consumer-1", pkg)
        status = engine.check_quota("consumer-1", pkg)
        assert status.used == 3
