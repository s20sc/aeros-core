"""Tests for the API Gateway, AuthService, and RateLimiter."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from aeros.marketplace.enums import TrustLevel
from aeros.marketplace.gateway import APIGateway, AuthService, RateLimiter, RequestTooLargeError
from aeros.marketplace.models import (
    APIKey,
    GatewayConfig,
    GatewayRequest,
    RoutingConstraints,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _future_iso(days: int = 30) -> str:
    return (datetime.now(UTC) + timedelta(days=days)).isoformat()


def _past_iso(days: int = 1) -> str:
    return (datetime.now(UTC) - timedelta(days=days)).isoformat()


def _make_key(
    key_id: str = "key-001",
    consumer_id: str = "consumer-1",
    scopes: tuple[str, ...] = ("invoke",),
    expires_at: str | None = None,
    rate_limit_override: int | None = None,
) -> APIKey:
    return APIKey(
        key_id=key_id,
        consumer_id=consumer_id,
        scopes=scopes,
        rate_limit_override=rate_limit_override,
        expires_at=expires_at,
        created_at=_now_iso(),
    )


def _make_request(
    request_id: str = "req-001",
    api_key_id: str = "key-001",
    consumer_id: str = "consumer-1",
    capability: str = "pick",
) -> GatewayRequest:
    return GatewayRequest(
        request_id=request_id,
        api_key_id=api_key_id,
        consumer_id=consumer_id,
        capability=capability,
        parameters={"object": "cup"},
        constraints=RoutingConstraints(trust_level=TrustLevel.MEDIUM),
        received_at=_now_iso(),
    )


@pytest.fixture
def auth() -> AuthService:
    return AuthService()


@pytest.fixture
def gateway() -> APIGateway:
    gw = APIGateway(config=GatewayConfig(rate_limit_per_minute=60, rate_limit_burst=10))
    return gw


# ---------------------------------------------------------------------------
# AuthService Tests
# ---------------------------------------------------------------------------


class TestAuthService:
    def test_register_and_authenticate_valid_key(self, auth: AuthService) -> None:
        """Valid key authenticates successfully."""
        key = _make_key(expires_at=_future_iso())
        auth.register_key(key)
        result = auth.authenticate("key-001")
        assert result is not None
        assert result.key_id == "key-001"

    def test_authenticate_unknown_key_returns_none(self, auth: AuthService) -> None:
        """Unknown key returns None."""
        assert auth.authenticate("nonexistent") is None

    def test_authenticate_expired_key_returns_none(self, auth: AuthService) -> None:
        """Expired key returns None."""
        key = _make_key(expires_at=_past_iso())
        auth.register_key(key)
        assert auth.authenticate("key-001") is None

    def test_authenticate_no_expiry_always_valid(self, auth: AuthService) -> None:
        """Key without expiry is always valid."""
        key = _make_key(expires_at=None)
        auth.register_key(key)
        assert auth.authenticate("key-001") is not None

    def test_has_scope_matching(self, auth: AuthService) -> None:
        """has_scope returns True for matching scope."""
        key = _make_key(scopes=("invoke", "read"))
        assert auth.has_scope(key, "invoke") is True

    def test_has_scope_missing(self, auth: AuthService) -> None:
        """has_scope returns False for missing scope."""
        key = _make_key(scopes=("read",))
        assert auth.has_scope(key, "admin") is False

    def test_revoke_removes_key(self, auth: AuthService) -> None:
        """Revoked key can no longer authenticate."""
        key = _make_key()
        auth.register_key(key)
        auth.revoke("key-001")
        assert auth.authenticate("key-001") is None


# ---------------------------------------------------------------------------
# RateLimiter Tests
# ---------------------------------------------------------------------------


class TestRateLimiter:
    def test_initial_requests_allowed(self) -> None:
        """First burst of requests is allowed."""
        limiter = RateLimiter(rate_per_minute=60, burst=5)
        for _ in range(5):
            assert limiter.is_allowed("consumer-1") is True

    def test_exceeds_burst_blocked(self) -> None:
        """Requests beyond burst capacity are blocked."""
        limiter = RateLimiter(rate_per_minute=60, burst=3)
        for _ in range(3):
            limiter.is_allowed("consumer-1")
        # 4th request should be blocked
        assert limiter.is_allowed("consumer-1") is False

    def test_reset_restores_capacity(self) -> None:
        """reset() restores bucket to full capacity."""
        limiter = RateLimiter(rate_per_minute=60, burst=2)
        limiter.is_allowed("consumer-1")
        limiter.is_allowed("consumer-1")
        assert limiter.is_allowed("consumer-1") is False
        limiter.reset("consumer-1")
        assert limiter.is_allowed("consumer-1") is True

    def test_different_consumers_independent(self) -> None:
        """Each consumer has an independent token bucket."""
        limiter = RateLimiter(rate_per_minute=60, burst=1)
        limiter.is_allowed("consumer-1")  # Exhaust consumer-1
        assert limiter.is_allowed("consumer-1") is False
        assert limiter.is_allowed("consumer-2") is True  # consumer-2 still has tokens


# ---------------------------------------------------------------------------
# APIGateway Tests
# ---------------------------------------------------------------------------


class TestAPIGateway:
    def test_valid_request_succeeds(self, gateway: APIGateway) -> None:
        """Valid request with good API key returns success response."""
        key = _make_key(expires_at=_future_iso())
        gateway._auth.register_key(key)
        response = gateway.handle(_make_request())
        assert response.result_data.get("status") == "ok"
        assert response.request_id == "req-001"

    def test_invalid_api_key_denied(self, gateway: APIGateway) -> None:
        """Request with invalid API key is denied."""
        response = gateway.handle(_make_request(api_key_id="bad-key"))
        assert "error" in response.result_data
        assert "invalid" in response.result_data["error"].lower()

    def test_expired_key_denied(self, gateway: APIGateway) -> None:
        """Request with expired API key is denied."""
        key = _make_key(expires_at=_past_iso())
        gateway._auth.register_key(key)
        response = gateway.handle(_make_request())
        assert "error" in response.result_data

    def test_rate_limit_enforced(self, gateway: APIGateway) -> None:
        """Excessive requests from same consumer are rate-limited."""
        key = _make_key(expires_at=_future_iso())
        gateway._auth.register_key(key)
        # Exhaust rate limiter
        gateway._rate_limiter.reset("consumer-1")
        for _ in range(10):  # burst=10
            gateway._rate_limiter.is_allowed("consumer-1")
        # Next request should be denied
        response = gateway.handle(_make_request())
        assert "error" in response.result_data
        assert "rate limit" in response.result_data["error"].lower()

    def test_audit_log_populated_on_success(self, gateway: APIGateway) -> None:
        """Successful request creates an audit entry."""
        key = _make_key(expires_at=_future_iso())
        gateway._auth.register_key(key)
        gateway.handle(_make_request())
        log = gateway.get_audit_log(consumer_id="consumer-1")
        assert len(log) >= 1
        assert log[-1].consumer_id == "consumer-1"
        assert log[-1].outcome == "success"

    def test_audit_log_populated_on_denial(self, gateway: APIGateway) -> None:
        """Denied request creates a denial audit entry."""
        gateway.handle(_make_request(api_key_id="bad-key"))
        log = gateway.get_audit_log()
        assert len(log) >= 1
        assert log[-1].outcome == "denied"
        assert log[-1].denial_reason is not None

    def test_get_audit_log_filter_by_consumer(self, gateway: APIGateway) -> None:
        """get_audit_log filters entries by consumer_id."""
        key1 = _make_key(key_id="key-001", consumer_id="consumer-1", expires_at=_future_iso())
        key2 = _make_key(key_id="key-002", consumer_id="consumer-2", expires_at=_future_iso())
        gateway._auth.register_key(key1)
        gateway._auth.register_key(key2)
        gateway.handle(_make_request(api_key_id="key-001", consumer_id="consumer-1"))
        gateway.handle(
            _make_request(request_id="req-002", api_key_id="key-002", consumer_id="consumer-2")
        )
        log = gateway.get_audit_log(consumer_id="consumer-1")
        assert all(e.consumer_id == "consumer-1" for e in log)

    def test_no_auth_mode(self) -> None:
        """Gateway with require_auth=False does not reject missing keys."""
        gw = APIGateway(config=GatewayConfig(require_auth=False))
        response = gw.handle(_make_request(api_key_id="any-key"))
        # Should not be a hard auth denial — rate limiter may still pass
        assert response.request_id == "req-001"

    # ------------------------------------------------------------------
    # Regression tests for Regressiones
    # ------------------------------------------------------------------

    def test_request_too_large_raises_error(self) -> None:
        """Regression: body exceeding max_request_body_bytes raises RequestTooLargeError."""
        gw = APIGateway(config=GatewayConfig(require_auth=False, max_request_body_bytes=1))
        big_request = GatewayRequest(
            request_id="req-big",
            api_key_id="any-key",
            consumer_id="consumer-1",
            capability="pick",
            parameters={"data": "x" * 10_000},
            constraints=RoutingConstraints(trust_level=TrustLevel.MEDIUM),
            received_at=_now_iso(),
        )
        with pytest.raises(RequestTooLargeError):
            gw.handle(big_request)

    def test_request_within_size_limit_succeeds(self) -> None:
        """Regression: body within max_request_body_bytes is accepted."""
        gw = APIGateway(config=GatewayConfig(require_auth=False, max_request_body_bytes=1_048_576))
        response = gw.handle(_make_request())
        assert response.request_id == "req-001"

    def test_audit_log_is_append_only_no_truncation(self) -> None:
        """Regression: audit log entries are never silently dropped; archived_count
        tracks evictions instead of deleting them.
        """
        # Drive enough entries to push past _MAX_AUDIT_LOG would be slow,
        # so verify the property by inspecting _archived_count after forcing
        # an overflow via monkey-patch on the private constant.
        import aeros.marketplace.gateway as gw_mod

        original = gw_mod._MAX_AUDIT_LOG
        try:
            gw_mod._MAX_AUDIT_LOG = 2  # tiny buffer for testing
            gw2 = APIGateway(config=GatewayConfig(require_auth=False))
            for i in range(5):
                req = GatewayRequest(
                    request_id=f"req-{i}",
                    api_key_id="any-key",
                    consumer_id="consumer-1",
                    capability="pick",
                    parameters={},
                    constraints=RoutingConstraints(trust_level=TrustLevel.MEDIUM),
                    received_at=_now_iso(),
                )
                gw2.handle(req)
            # Some entries must have been archived, not silently lost
            assert gw2._archived_count > 0
            # In-memory log is bounded
            assert len(gw2._audit_log) <= 2
            # Total accounted = archived + in-memory
            assert gw2._archived_count + len(gw2._audit_log) == 5
        finally:
            gw_mod._MAX_AUDIT_LOG = original
