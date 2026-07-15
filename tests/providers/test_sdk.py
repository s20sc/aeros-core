"""Tests for PlannerProvider ABC and ProviderRegistry."""

from __future__ import annotations

import threading

import pytest

from aeros.providers.sdk import (
    DuplicateProviderError,
    PlannerProvider,
    ProviderNotFoundError,
    ProviderRegistry,
)
from aeros.providers.types import AEROSDecision, ProviderConfig, TraceReport


class FakeProvider(PlannerProvider):
    """Minimal test double for PlannerProvider."""

    def __init__(
        self,
        pid: str = "fake",
        version: str = "0.1.0",
        *,
        shutdown_fail: bool = False,
    ) -> None:
        self._id = pid
        self._version = version
        self._shutdown_fail = shutdown_fail
        self.initialized = False
        self.decisions: list[AEROSDecision] = []
        self.traces: list[TraceReport] = []
        self.shutdown_called = False

    @property
    def provider_id(self) -> str:
        return self._id

    @property
    def provider_version(self) -> str:
        return self._version

    async def initialize(self, config: ProviderConfig) -> None:
        self.initialized = True

    async def receive_decision(self, decision: AEROSDecision) -> None:
        self.decisions.append(decision)

    async def receive_trace(self, trace: TraceReport) -> None:
        self.traces.append(trace)

    async def shutdown(self) -> None:
        self.shutdown_called = True
        if self._shutdown_fail:
            raise RuntimeError("intentional shutdown failure")


@pytest.fixture
def registry() -> ProviderRegistry:
    return ProviderRegistry()


@pytest.fixture
def provider() -> FakeProvider:
    return FakeProvider()


# --- register / get ---


def test_register_and_get(registry: ProviderRegistry, provider: FakeProvider):
    registry.register(provider)
    assert registry.get("fake") is provider


def test_get_missing_returns_none(registry: ProviderRegistry):
    assert registry.get("nonexistent") is None


def test_duplicate_register_raises(registry: ProviderRegistry, provider: FakeProvider):
    registry.register(provider)
    with pytest.raises(DuplicateProviderError):
        registry.register(FakeProvider(pid="fake"))


# --- unregister ---


def test_unregister(registry: ProviderRegistry, provider: FakeProvider):
    registry.register(provider)
    registry.unregister("fake")
    assert registry.get("fake") is None


def test_unregister_missing_raises(registry: ProviderRegistry):
    with pytest.raises(ProviderNotFoundError):
        registry.unregister("ghost")


# --- list_all ---


def test_list_all_empty(registry: ProviderRegistry):
    assert registry.list_all() == []


def test_list_all_sorted(registry: ProviderRegistry):
    registry.register(FakeProvider("z-provider"))
    registry.register(FakeProvider("a-provider"))
    assert registry.list_all() == ["a-provider", "z-provider"]


# --- initialize_all ---


async def test_initialize_all(registry: ProviderRegistry, provider: FakeProvider):
    registry.register(provider)
    configs = {"fake": ProviderConfig(provider_id="fake")}
    await registry.initialize_all(configs)
    assert provider.initialized is True


async def test_initialize_all_skips_missing_config(
    registry: ProviderRegistry, provider: FakeProvider
):
    """Provider without a config entry should be skipped, not crash."""
    registry.register(provider)
    await registry.initialize_all({})
    assert provider.initialized is False


# --- shutdown_all ---


async def test_shutdown_all(registry: ProviderRegistry, provider: FakeProvider):
    registry.register(provider)
    await registry.shutdown_all()
    assert provider.shutdown_called is True


async def test_shutdown_all_continues_on_failure(registry: ProviderRegistry):
    """Even if one provider fails shutdown, others still get shut down."""
    good = FakeProvider("good")
    bad = FakeProvider("bad", shutdown_fail=True)
    registry.register(bad)
    registry.register(good)
    # Should NOT raise despite bad provider failing
    await registry.shutdown_all()
    assert good.shutdown_called is True
    assert bad.shutdown_called is True


# --- supported_schema_version default ---


def test_default_schema_version(provider: FakeProvider):
    assert provider.supported_schema_version == "v1"


# --- Regression — threading.Lock actually protects registry ops ---


def test_register_uses_threading_lock(registry: ProviderRegistry):
    """registry._lock must be a threading.Lock, not asyncio.Lock."""
    import threading as _threading

    # The sync lock should be a real threading lock (RLock or Lock).
    assert isinstance(registry._lock, type(_threading.Lock()))


def test_concurrent_register_no_duplicate(registry: ProviderRegistry):
    """Concurrent registrations from multiple threads should not corrupt state."""
    errors: list[Exception] = []
    registered: list[str] = []

    def register_unique(pid: str) -> None:
        try:
            registry.register(FakeProvider(pid=pid))
            registered.append(pid)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=register_unique, args=(f"p{i}",)) for i in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # No unexpected errors; every registered ID must appear in list_all.
    assert not errors
    assert sorted(registered) == registry.list_all()


def test_concurrent_duplicate_register_raises(registry: ProviderRegistry):
    """Only one thread wins when both try to register the same ID."""
    results: list[str] = []

    def try_register() -> None:
        try:
            registry.register(FakeProvider(pid="shared"))
            results.append("ok")
        except Exception:  # noqa: BLE001
            results.append("dup")

    threads = [threading.Thread(target=try_register) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # Exactly one registration must succeed.
    assert results.count("ok") == 1
    assert results.count("dup") == 4
