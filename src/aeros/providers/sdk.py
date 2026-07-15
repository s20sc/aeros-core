"""Provider SDK: PlannerProvider ABC and ProviderRegistry with lifecycle management."""

from __future__ import annotations

import asyncio
import logging
import threading
from abc import ABC, abstractmethod

from aeros.providers.types import AEROSDecision, ProviderConfig, TraceReport

logger = logging.getLogger(__name__)


class DuplicateProviderError(Exception):
    """Raised when registering a provider with an already-registered ID."""


class ProviderNotFoundError(Exception):
    """Raised when looking up a provider that has not been registered."""


class PlannerProvider(ABC):
    """Abstract base class for all AEROS planner provider integrations."""

    @property
    @abstractmethod
    def provider_id(self) -> str:
        """Unique stable identifier for this provider."""
        ...

    @property
    @abstractmethod
    def provider_version(self) -> str:
        """Semantic version string of the provider implementation."""
        ...

    @property
    def supported_schema_version(self) -> str:
        """JSON Schema version this provider targets (default: v1)."""
        return "v1"

    @abstractmethod
    async def initialize(self, config: ProviderConfig) -> None:
        """Set up connections and internal state using the supplied config."""
        ...

    @abstractmethod
    async def receive_decision(self, decision: AEROSDecision) -> None:
        """Handle an AEROS governance decision for a previously submitted intent."""
        ...

    @abstractmethod
    async def receive_trace(self, trace: TraceReport) -> None:
        """Handle an execution trace report for a completed intent."""
        ...

    @abstractmethod
    async def shutdown(self) -> None:
        """Release resources and gracefully terminate the provider."""
        ...


class ProviderRegistry:
    """Thread-safe registry for managing the lifecycle of PlannerProvider instances."""

    def __init__(self) -> None:
        self._providers: dict[str, PlannerProvider] = {}
        # threading.Lock guards synchronous read/write access to _providers.
        # asyncio.Lock cannot be used in sync methods, so threading.Lock is correct here.
        self._lock = threading.Lock()
        self._async_lock = asyncio.Lock()

    def register(self, provider: PlannerProvider) -> None:
        """Add provider to registry; raises DuplicateProviderError if ID exists."""
        with self._lock:
            pid = provider.provider_id
            if pid in self._providers:
                raise DuplicateProviderError(f"Provider already registered: {pid!r}")
            self._providers[pid] = provider
        logger.debug("Registered provider %r", pid)

    def unregister(self, provider_id: str) -> None:
        """Remove provider by ID; raises ProviderNotFoundError if missing."""
        with self._lock:
            if provider_id not in self._providers:
                raise ProviderNotFoundError(f"Provider not found: {provider_id!r}")
            del self._providers[provider_id]
        logger.debug("Unregistered provider %r", provider_id)

    def get(self, provider_id: str) -> PlannerProvider | None:
        """Return the provider for the given ID, or None if not found."""
        with self._lock:
            return self._providers.get(provider_id)

    def list_all(self) -> list[str]:
        """Return sorted list of all registered provider IDs."""
        with self._lock:
            return sorted(self._providers.keys())

    async def initialize_all(self, configs: dict[str, ProviderConfig]) -> None:
        """Initialize all registered providers using per-ID configs.

        Providers without a matching config entry are skipped with a warning.
        """
        async with self._async_lock:
            for pid, provider in self._providers.items():
                config = configs.get(pid)
                if config is None:
                    logger.warning("No config for provider %r — skipping init", pid)
                    continue
                try:
                    await provider.initialize(config)
                    logger.info("Initialized provider %r", pid)
                except Exception:
                    logger.exception("Failed to initialize provider %r", pid)
                    raise

    async def shutdown_all(self) -> None:
        """Shut down all registered providers; continues even if one fails."""
        async with self._async_lock:
            errors: list[tuple[str, BaseException]] = []
            for pid, provider in self._providers.items():
                try:
                    await provider.shutdown()
                    logger.info("Shut down provider %r", pid)
                except Exception as exc:
                    logger.exception("Error shutting down provider %r", pid)
                    errors.append((pid, exc))
            if errors:
                failed = ", ".join(pid for pid, _ in errors)
                logger.error("Shutdown errors for providers: %s", failed)
