"""Billing Engine — usage tracking, quota enforcement, and invoicing.

Tracks per-consumer invocation counts, checks quotas, records charges,
and produces monthly statements.  All amounts are Decimal.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from decimal import Decimal

from aeros.marketplace.enums import PricingType
from aeros.marketplace.models import (
    BillingRecord,
    ECMPackage,
    MonthlyStatement,
    QuotaStatus,
    UsageRecord,
)


class BillingEngine:
    """Central billing component for the AEROS Marketplace.

    Responsibilities:
    - Check quota before each invocation
    - Record a BillingRecord for every billable call
    - Aggregate UsageRecords over a billing period
    - Generate MonthlyStatements per consumer
    """

    def __init__(self) -> None:
        # Maps (consumer_id, package_id) -> list of BillingRecord
        self._charges: dict[tuple[str, str], list[BillingRecord]] = {}
        # Maps (consumer_id, package_id) -> invocation count this period
        self._usage_counts: dict[tuple[str, str], int] = {}

    def check_quota(
        self,
        consumer_id: str,
        package: ECMPackage,
    ) -> QuotaStatus:
        """Return current quota status for the (consumer, package) pair.

        Does NOT consume a quota unit; call record_invocation after a
        successful dispatch.
        """
        key = (consumer_id, package.package_id)
        used = self._usage_counts.get(key, 0)
        limit = package.pricing.monthly_quota

        # Calculate next reset at end of current month
        now = datetime.now(UTC)
        if now.month == 12:
            resets_at = now.replace(
                year=now.year + 1, month=1, day=1, hour=0, minute=0, second=0, microsecond=0
            )
        else:
            resets_at = now.replace(
                month=now.month + 1, day=1, hour=0, minute=0, second=0, microsecond=0
            )

        if limit is None:
            return QuotaStatus(
                allowed=True,
                used=used,
                limit=None,
                resets_at=resets_at.isoformat(),
                reason="unlimited quota",
            )

        allowed = used < limit
        reason = "" if allowed else f"quota exhausted ({used}/{limit})"
        return QuotaStatus(
            allowed=allowed,
            used=used,
            limit=limit,
            resets_at=resets_at.isoformat(),
            reason=reason,
        )

    def record_invocation(
        self,
        consumer_id: str,
        package: ECMPackage,
    ) -> BillingRecord | None:
        """Persist a billable invocation and return the BillingRecord.

        Returns None for FREE packages — free tier never produces billing records
        or invoice line items.  Usage counts are still incremented for quota
        enforcement purposes.
        """
        key = (consumer_id, package.package_id)
        # Always track usage count (quota enforcement applies to free tier too).
        self._usage_counts[key] = self._usage_counts.get(key, 0) + 1

        if package.pricing.type == PricingType.FREE:
            # Free tier: no billing record created.
            return None

        amount = self._calculate_charge(package)
        record = BillingRecord(
            record_id=self._make_record_id(),
            package_id=package.package_id,
            consumer_id=consumer_id,
            amount=amount,
            currency=package.pricing.currency,
            timestamp=self._now_iso(),
        )
        if key not in self._charges:
            self._charges[key] = []
        self._charges[key].append(record)
        return record

    def get_usage(
        self,
        consumer_id: str,
        package_id: str,
        period_start: str,
        period_end: str,
    ) -> UsageRecord:
        """Aggregate usage for a consumer/package pair over a period."""
        key = (consumer_id, package_id)
        records = self._charges.get(key, [])

        start_dt = datetime.fromisoformat(period_start.replace("Z", "+00:00"))
        end_dt = datetime.fromisoformat(period_end.replace("Z", "+00:00"))

        # Filter by period
        in_period = [
            r
            for r in records
            if _parse_iso(r.timestamp) >= start_dt and _parse_iso(r.timestamp) <= end_dt
        ]

        invocation_count = len(in_period)
        billed_amount = sum((r.amount for r in in_period), Decimal("0.00"))

        return UsageRecord(
            record_id=self._make_record_id(),
            package_id=package_id,
            consumer_id=consumer_id,
            invocation_count=invocation_count,
            billed_amount=billed_amount,
            period_start=period_start,
            period_end=period_end,
        )

    def generate_statement(
        self,
        consumer_id: str,
        year: int,
        month: int,
    ) -> MonthlyStatement:
        """Produce a MonthlyStatement for the given consumer and calendar month."""
        # Compute period bounds
        period_start = datetime(year, month, 1, tzinfo=UTC).isoformat()
        if month == 12:
            period_end = datetime(year + 1, 1, 1, tzinfo=UTC).isoformat()
        else:
            period_end = datetime(year, month + 1, 1, tzinfo=UTC).isoformat()

        # Collect all packages this consumer has charges for
        package_ids = {pkg_id for (cid, pkg_id) in self._charges if cid == consumer_id}

        usage_records: list[UsageRecord] = []
        total = Decimal("0.00")
        currency = "USD"

        for pkg_id in sorted(package_ids):
            record = self.get_usage(consumer_id, pkg_id, period_start, period_end)
            if record.invocation_count > 0:
                usage_records.append(record)
                total += record.billed_amount
                # Get currency from charges
                key = (consumer_id, pkg_id)
                charges = self._charges.get(key, [])
                if charges:
                    currency = charges[0].currency

        return MonthlyStatement(
            consumer_id=consumer_id,
            year=year,
            month=month,
            total_amount=total,
            currency=currency,
            records=tuple(usage_records),
        )

    def total_billed(self, consumer_id: str) -> Decimal:
        """Return the cumulative billed amount across all time for a consumer."""
        total = Decimal("0.00")
        for (cid, _), records in self._charges.items():
            if cid == consumer_id:
                total += sum((r.amount for r in records), Decimal("0.00"))
        return total

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _calculate_charge(self, package: ECMPackage) -> Decimal:
        """Determine the charge for a single invocation given the pricing model."""
        if package.pricing.type == PricingType.FREE:
            return Decimal("0.00")
        elif package.pricing.type == PricingType.PER_INVOCATION:
            return package.pricing.price_per_invocation
        elif package.pricing.type == PricingType.SUBSCRIPTION:
            # Subscription: no per-invocation charge
            return Decimal("0.00")
        return Decimal("0.00")

    @staticmethod
    def _make_record_id() -> str:
        """Generate a unique billing record id."""
        return f"bill-{uuid.uuid4().hex[:12]}"

    @staticmethod
    def _now_iso() -> str:
        """Return the current UTC time as an ISO 8601 string."""
        return datetime.now(UTC).isoformat()


def _parse_iso(ts: str) -> datetime:
    """Parse an ISO 8601 timestamp string into a timezone-aware datetime."""
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))
