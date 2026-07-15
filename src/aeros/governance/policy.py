"""Backward-compatibility shim: re-exports from aeros.governance.policy subpackage."""

from __future__ import annotations

from aeros.governance.policy.engine import PermissionResult, PolicyEngine, SystemPolicy

__all__ = [
    "PermissionResult",
    "PolicyEngine",
    "SystemPolicy",
]
