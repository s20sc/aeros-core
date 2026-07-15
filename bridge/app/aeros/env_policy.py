"""Environment-scoped policy multipliers.

Implements the AEROS design's `ENV_POLICIES` table as a config-driven,
typed lookup the bridge's policy + watcher + recovery layers consult to scale
ECM-declared limits to the operating environment (sim_relaxed, real_restricted,
human_shared, test_audit).

The active environment for a given StructuredIntent is resolved in this order:

  1. `intent.context.world_state_snapshot.environment` (planner-declared)
  2. The YAML's `default_environment` field
  3. `"sim_relaxed"` as a hard-coded last-resort fallback

If the planner names an environment that is not declared in YAML, the lookup
falls back to the default and emits a structured trace event so the verdict
path stays auditable.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from bridge.schemas.structured_intent import StructuredIntent

logger = logging.getLogger(__name__)

_DEFAULT_POLICY_FILE = (
    Path(__file__).parent.parent.parent / "configs" / "env_policies.yaml"
)


@dataclass(frozen=True)
class EnvPolicy:
    """Per-environment policy parameters scaled into ECM limits at decision time."""

    name: str
    description: str
    max_speed_mult: float
    max_force_mult: float
    approval_required: bool
    max_retries: int
    watcher_sensitivity: float
    forbidden_zones: tuple[str, ...]

    def scale_speed(self, base_max: float) -> float:
        """Return the env-adjusted speed cap for an ECM declaring `base_max`."""
        return base_max * self.max_speed_mult

    def scale_force(self, base_max: float) -> float:
        """Return the env-adjusted force cap for an ECM declaring `base_max`."""
        return base_max * self.max_force_mult


_HARDCODED_FALLBACK = EnvPolicy(
    name="sim_relaxed",
    description="Hard-coded fallback when no YAML config is loaded.",
    max_speed_mult=1.0,
    max_force_mult=1.0,
    approval_required=False,
    max_retries=5,
    watcher_sensitivity=0.3,
    forbidden_zones=(),
)


class EnvPolicyRegistry:
    """Loaded view over the env_policies.yaml config.

    Constructed once at bridge startup and consulted by policy / watcher /
    recovery to translate "what env are we in?" into typed scalars.
    """

    def __init__(
        self,
        policies: dict[str, EnvPolicy],
        default_environment: str,
    ) -> None:
        self._policies = policies
        self._default_environment = default_environment
        if default_environment not in policies and policies:
            logger.warning(
                "default_environment %r is not declared; first declared env will be used.",
                default_environment,
            )

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "EnvPolicyRegistry":
        """Load and parse env_policies.yaml; missing file → registry with the hard-coded fallback only."""
        target = Path(path) if path else _DEFAULT_POLICY_FILE
        if not target.exists():
            logger.warning("env_policies.yaml not found at %s; using hard-coded fallback.", target)
            return cls(
                policies={_HARDCODED_FALLBACK.name: _HARDCODED_FALLBACK},
                default_environment=_HARDCODED_FALLBACK.name,
            )

        with open(target, encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}

        env_blocks: dict[str, Any] = raw.get("environments") or {}
        policies: dict[str, EnvPolicy] = {}
        for name, block in env_blocks.items():
            policies[name] = EnvPolicy(
                name=name,
                description=str(block.get("description", "")),
                max_speed_mult=float(block.get("max_speed_mult", 1.0)),
                max_force_mult=float(block.get("max_force_mult", 1.0)),
                approval_required=bool(block.get("approval_required", False)),
                max_retries=int(block.get("max_retries", 3)),
                watcher_sensitivity=float(block.get("watcher_sensitivity", 0.5)),
                forbidden_zones=tuple(block.get("forbidden_zones") or ()),
            )

        default_environment = str(raw.get("default_environment", "sim_relaxed"))
        logger.info(
            "EnvPolicyRegistry loaded %d environments from %s (default=%s)",
            len(policies),
            target,
            default_environment,
        )
        return cls(policies=policies, default_environment=default_environment)

    @property
    def default_environment(self) -> str:
        return self._default_environment

    def names(self) -> list[str]:
        return list(self._policies.keys())

    def get(self, env_name: str | None) -> EnvPolicy:
        """Return the EnvPolicy for `env_name`, falling back to default then hard-coded."""
        if env_name and env_name in self._policies:
            return self._policies[env_name]
        if env_name and env_name not in self._policies:
            logger.warning(
                "Unknown environment %r requested; falling back to default %r.",
                env_name,
                self._default_environment,
            )
        if self._default_environment in self._policies:
            return self._policies[self._default_environment]
        return _HARDCODED_FALLBACK

    def resolve_for_intent(self, intent: StructuredIntent) -> EnvPolicy:
        """Resolve the active environment for an intent and return its EnvPolicy."""
        env_name = self._intent_env_name(intent)
        return self.get(env_name)

    @staticmethod
    def _intent_env_name(intent: StructuredIntent) -> str | None:
        """Pluck the planner-declared environment from world_state_snapshot, if any."""
        if not intent.context:
            return None
        snapshot = intent.context.world_state_snapshot or {}
        value = snapshot.get("environment")
        if isinstance(value, str) and value:
            return value
        return None
