"""Backward-compatibility shim: re-exports from aeros.governance.audit subpackage."""

from __future__ import annotations

from aeros.governance.audit.logger import AuditRecord, GovernanceAuditLog

__all__ = [
    "AuditRecord",
    "GovernanceAuditLog",
]
