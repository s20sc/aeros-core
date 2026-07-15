"""Provider adapter implementations: OpenClaw, Claude LLM, and Rule Engine."""

from __future__ import annotations

from aeros.providers.adapters.claude_llm import ClaudeLLMAdapter
from aeros.providers.adapters.openclaw import OpenClawAdapter
from aeros.providers.adapters.rule_engine import Rule, RuleEngineAdapter
from aeros.providers.adapters.template import TemplateProvider
from aeros.providers.sdk import ProviderRegistry

__all__ = [
    "ClaudeLLMAdapter",
    "OpenClawAdapter",
    "Rule",
    "RuleEngineAdapter",
    "TemplateProvider",
    "AdapterRegistry",
    "create_default_registry",
]


class AdapterRegistry(ProviderRegistry):
    """ProviderRegistry pre-populated with all three built-in adapters."""

    def __init__(
        self,
        openclaw: OpenClawAdapter | None = None,
        claude_llm: ClaudeLLMAdapter | None = None,
        rule_engine: RuleEngineAdapter | None = None,
    ) -> None:
        super().__init__()
        self.register(openclaw or OpenClawAdapter())
        self.register(claude_llm or ClaudeLLMAdapter())
        self.register(rule_engine or RuleEngineAdapter())


def create_default_registry() -> AdapterRegistry:
    """Return an AdapterRegistry with all three built-in adapters registered."""
    return AdapterRegistry()
