"""Runtime gateway: policy-gated async skill execution with audit logging."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from aeros.governance.audit import GovernanceAuditLog
from aeros.governance.policy import PolicyEngine

if TYPE_CHECKING:
    from aeros.runtime.persona_emit import PersonaAdaptationEmitter

logger = logging.getLogger(__name__)


class RuntimeGateway:
    """Execution gateway: checks policy before running skills."""

    def __init__(
        self,
        policy: PolicyEngine,
        audit: GovernanceAuditLog,
        *,
        persona_emitter: PersonaAdaptationEmitter | None = None,
    ) -> None:
        """Inject policy engine and audit log.

        ``persona_emitter`` is optional: when provided, every
        ``allow`` / ``skill_failure`` / ``skill_crash`` outcome feeds
        the failure-threshold path so consecutive failures of
        a capability auto-emit a signed ``skill_confidence_decrease``
        row. Wiring it None preserves the pre-persona-adaptation
        behaviour verbatim — used by tests that don't construct an
        emitter.
        """
        self._policy = policy
        self._audit = audit
        self._persona_emitter = persona_emitter

    async def execute_with_policy(
        self,
        skill_name: str,
        skill_fn: Callable[..., Any],
        ecm_id: str,
        ecm_permissions: dict[str, Any],
    ) -> dict[str, Any]:
        """Check permission, then execute skill with timing and audit trail.

        Returns a normalized result dict with keys:
          status, skill, ecm_id, elapsed_ms, result (on success), reason (on deny/error).
        """
        # 1. Check permission
        perm = self._policy.check_permission(skill_name, ecm_id, ecm_permissions)

        if not perm.allowed:
            self._audit.record(skill_name, ecm_id, "deny", perm.reason)
            logger.warning("Skill denied: %s/%s — %s", skill_name, ecm_id, perm.reason)
            return {
                "status": "deny",
                "skill": skill_name,
                "ecm_id": ecm_id,
                "reason": perm.reason,
                "elapsed_ms": 0.0,
            }

        # 2. Execute skill with timing
        start = time.perf_counter()
        try:
            if asyncio.iscoroutinefunction(skill_fn):
                result = await skill_fn()
            else:
                result = skill_fn()
        except Exception as exc:  # noqa: BLE001
            elapsed_ms = (time.perf_counter() - start) * 1000
            reason = f"{type(exc).__name__}: {exc}"
            self._audit.record(skill_name, ecm_id, "skill_crash", reason)
            logger.exception("Skill crashed: %s/%s", skill_name, ecm_id)
            self._notify_persona_failure(skill_name)
            return {
                "status": "skill_crash",
                "skill": skill_name,
                "ecm_id": ecm_id,
                "reason": reason,
                "elapsed_ms": round(elapsed_ms, 3),
            }

        elapsed_ms = (time.perf_counter() - start) * 1000

        # 3. Normalize result and record outcome
        if isinstance(result, dict) and result.get("status") == "failure":
            self._audit.record(skill_name, ecm_id, "skill_failure", result.get("reason"))
            logger.warning("Skill failed: %s/%s", skill_name, ecm_id)
            self._notify_persona_failure(skill_name)
            return {
                "status": "skill_failure",
                "skill": skill_name,
                "ecm_id": ecm_id,
                "reason": result.get("reason"),
                "elapsed_ms": round(elapsed_ms, 3),
            }

        self._audit.record(skill_name, ecm_id, "allow")
        logger.info("Skill completed: %s/%s in %.1fms", skill_name, ecm_id, elapsed_ms)
        self._notify_persona_success(skill_name)
        return {
            "status": "allow",
            "skill": skill_name,
            "ecm_id": ecm_id,
            "result": result,
            "elapsed_ms": round(elapsed_ms, 3),
        }

    def _notify_persona_failure(self, skill_name: str) -> None:
        """Forward a skill failure / crash to the persona auto-emit hook.

        Swallows emitter-internal exceptions so a misconfigured signer
        cannot break the runtime path — auto-emit is observability, not
        control flow. Real failures still surface in logs.
        """
        if self._persona_emitter is None:
            return
        try:
            self._persona_emitter.record_skill_failure(skill_name)
        except Exception:  # noqa: BLE001
            logger.exception("persona auto-emit (skill_failure) raised; continuing")

    def _notify_persona_success(self, skill_name: str) -> None:
        if self._persona_emitter is None:
            return
        try:
            self._persona_emitter.record_skill_success(skill_name)
        except Exception:  # noqa: BLE001
            logger.exception("persona auto-emit (skill_success) raised; continuing")
