"""Fleet transport implementations.

InProcessTransport routes messages between FleetNode instances in the same
process — useful for unit tests and simulation without network overhead.
"""

from __future__ import annotations

import asyncio
from typing import Any

from aeros.fleet.interfaces import FleetTransport
from aeros.fleet.types import (
    AlertPriority,
    CapabilityAd,
    DelegationDenial,
    DelegationGrant,
    DelegationRequest,
    PeerTakeoverRequest,
    TakeoverResult,
)

# Priority ordering: higher index = higher priority when dequeuing
_PRIORITY_ORDER: list[AlertPriority] = [
    AlertPriority.CRITICAL,
    AlertPriority.HIGH,
    AlertPriority.NORMAL,
    AlertPriority.LOW,
]


class InProcessTransport(FleetTransport):
    """Routes messages between FleetNode instances in the same process.

    Used for testing multi-robot scenarios without real gRPC.
    Thread-safe via asyncio.Lock for concurrent send scenarios.
    """

    def __init__(self) -> None:
        # robot_id → FleetNode-like object with handler methods
        self._nodes: dict[str, Any] = {}
        self._lock = asyncio.Lock()

    def register_node(self, robot_id: str, node: Any) -> None:
        """Register a node so this transport can route messages to it."""
        self._nodes[robot_id] = node

    def unregister_node(self, robot_id: str) -> None:
        """Remove a node from the routing table."""
        self._nodes.pop(robot_id, None)

    @property
    def node_count(self) -> int:
        """Return current number of registered nodes."""
        return len(self._nodes)

    # ------------------------------------------------------------------
    # FleetTransport implementation
    # ------------------------------------------------------------------

    async def send_delegation_request(
        self,
        target_robot_id: str,
        request: DelegationRequest,
    ) -> DelegationGrant | DelegationDenial:
        """Route a delegation request to the target node's handler.

        Expects target node to expose handle_delegation_request(request).
        Returns DelegationDenial if the target is not registered.
        """
        async with self._lock:
            node = self._nodes.get(target_robot_id)
        if node is None:
            return DelegationDenial(
                request_id=request.request_id,
                reason=f"target robot '{target_robot_id}' not reachable",
            )
        result: DelegationGrant | DelegationDenial = await node.handle_delegation_request(request)
        return result

    async def send_peer_takeover(
        self,
        target_robot_id: str,
        request: PeerTakeoverRequest,
    ) -> TakeoverResult:
        """Route a peer takeover request to the target node's handler.

        Expects target node to expose handle_peer_takeover(request).
        Returns failure TakeoverResult if target is not registered.
        """
        async with self._lock:
            node = self._nodes.get(target_robot_id)
        if node is None:
            return TakeoverResult(
                success=False,
                error=f"target robot '{target_robot_id}' not reachable",
            )
        result: TakeoverResult = await node.handle_peer_takeover(request)
        return result

    async def broadcast_capabilities(self, ad: CapabilityAd) -> None:
        """Fan-out capability advertisement to all registered nodes except sender.

        Each node must expose handle_capability_ad(ad).  Errors from
        individual nodes are suppressed so one bad node cannot block others.
        """
        async with self._lock:
            targets = [
                node
                for rid, node in self._nodes.items()
                if rid != ad.robot_id and hasattr(node, "handle_capability_ad")
            ]
        if targets:
            results = await asyncio.gather(
                *[node.handle_capability_ad(ad) for node in targets],
                return_exceptions=True,
            )
            # Suppress individual node errors to avoid cascading failures
            _ = results

    async def send_heartbeat(self, robot_id: str) -> None:
        """Notify all registered nodes of a heartbeat from robot_id.

        Nodes that expose handle_heartbeat(robot_id) will be called.
        Useful for registry liveness updates in tests.
        """
        async with self._lock:
            targets = [node for node in self._nodes.values() if hasattr(node, "handle_heartbeat")]
        if targets:
            await asyncio.gather(
                *[node.handle_heartbeat(robot_id) for node in targets],
                return_exceptions=True,
            )


class MessagePriorityQueue:
    """Priority-based message queue for bandwidth simulation.

    Higher priority messages are dequeued first.
    Uses separate asyncio.Queue per priority level with a shared size cap.
    """

    def __init__(self, max_size: int = 1000) -> None:
        # One queue per priority level; dequeue inspects highest priority first
        self._queues: dict[AlertPriority, asyncio.Queue[Any]] = {
            p: asyncio.Queue() for p in AlertPriority
        }
        self._total = 0
        self._max_size = max_size
        # Event used to wake blocked get() callers when new messages arrive
        self._not_empty = asyncio.Event()

    async def put(self, message: Any, priority: AlertPriority = AlertPriority.NORMAL) -> bool:
        """Add message to the queue at the given priority level.

        Returns False (and drops message) only when queue is full AND priority
        is LOW.  CRITICAL messages are always accepted even when full.
        HIGH and NORMAL messages are also accepted when at capacity.
        """
        if self._total >= self._max_size:
            if priority == AlertPriority.LOW:
                return False
            # CRITICAL / HIGH / NORMAL bypass the cap
        await self._queues[priority].put(message)
        self._total += 1
        self._not_empty.set()
        return True

    async def get(self) -> Any:
        """Return the highest priority available message.

        Checks CRITICAL → HIGH → NORMAL → LOW in order.
        Blocks until at least one message is available.
        """
        while True:
            for priority in _PRIORITY_ORDER:
                q = self._queues[priority]
                if not q.empty():
                    message = await q.get()
                    self._total -= 1
                    # Update event state — clear if now empty
                    if self._total == 0:
                        self._not_empty.clear()
                    return message
            # No messages available — wait for the next put()
            self._not_empty.clear()
            await self._not_empty.wait()

    @property
    def size(self) -> int:
        """Total number of messages across all priority queues."""
        return self._total

    def is_empty(self) -> bool:
        """Return True when no messages are queued at any priority."""
        return self._total == 0
