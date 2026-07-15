"""SQLite-backed durability for the bridge's request-scoped state stores.

The in-memory dict is capped at ``execution_store_max``
entries via FIFO eviction so the bridge cannot OOM. These classes layer a
SQLite sidecar on top so an evicted entry is still queryable post-restart
— the durable record lives on disk while the hot path stays in memory.

The two store classes live alongside the bridge app so the lifespan can
inject them without crossing the ``aeros.runtime`` package boundary
(``EpisodicStore`` already lives there for the PersistentAgent's audit
chain; these stores are bridge-private).
"""

from bridge.app.store.evolution_audit_store import EvolutionAuditStore
from bridge.app.store.execution_store import ExecutionStore

__all__ = ["EvolutionAuditStore", "ExecutionStore"]
