"""Template adapter: minimal PlannerProvider implementation for reference."""

from __future__ import annotations

import logging

from aeros.providers.sdk import PlannerProvider
from aeros.providers.types import AEROSDecision, ProviderConfig, TraceReport

logger = logging.getLogger(__name__)


class TemplateProvider(PlannerProvider):
    """No-op provider for use as a starting template or in tests."""

    def __init__(self, pid: str = "template", version: str = "0.1.0") -> None:
        self._id = pid
        self._version = version

    @property
    def provider_id(self) -> str:
        return self._id

    @property
    def provider_version(self) -> str:
        return self._version

    async def initialize(self, config: ProviderConfig) -> None:
        """No-op initialization."""
        logger.info("TemplateProvider %r initialized", self._id)

    async def receive_decision(self, decision: AEROSDecision) -> None:
        """Log received decision; override in real implementations."""
        logger.info("TemplateProvider received decision %r", decision.decision_id)

    async def receive_trace(self, trace: TraceReport) -> None:
        """Log received trace; override in real implementations."""
        logger.info("TemplateProvider received trace %r", trace.trace_id)

    async def shutdown(self) -> None:
        """No-op shutdown."""
        logger.info("TemplateProvider %r shut down", self._id)
