"""Tests for InProcessTransport and MessagePriorityQueue in comms.py."""

from __future__ import annotations

import asyncio

import pytest

from aeros.fleet.comms import InProcessTransport, MessagePriorityQueue
from aeros.fleet.types import (
    AlertPriority,
    CapabilityAd,
    DelegationDenial,
    DelegationGrant,
    DelegationRequest,
    PeerTakeoverRequest,
    TakeoverResult,
    TrustLevel,
)

# ---------------------------------------------------------------------------
# Helpers / Fakes
# ---------------------------------------------------------------------------


def make_delegation_request(
    request_id: str = "req-1",
    requester_id: str = "robot-a",
    executor_id: str = "robot-b",
    capability: str = "navigate",
) -> DelegationRequest:
    return DelegationRequest(
        request_id=request_id,
        requester_id=requester_id,
        executor_id=executor_id,
        capability=capability,
        trust_level=TrustLevel.CAPABILITY,
    )


def make_grant(request_id: str = "req-1") -> DelegationGrant:
    return DelegationGrant(
        delegation_id="del-1",
        request_id=request_id,
        executor_id="robot-b",
        capability="navigate",
    )


def make_takeover_request(
    failed_robot_id: str = "robot-failed",
    capability: str = "navigate",
) -> PeerTakeoverRequest:
    return PeerTakeoverRequest(failed_robot_id=failed_robot_id, capability=capability)


def make_capability_ad(robot_id: str = "robot-a") -> CapabilityAd:
    return CapabilityAd(
        robot_id=robot_id,
        capabilities=frozenset(["navigate", "sense"]),
    )


class FakeNode:
    """Minimal handler node used in transport tests."""

    def __init__(self, robot_id: str) -> None:
        self.robot_id = robot_id
        self.received_delegation_requests: list[DelegationRequest] = []
        self.received_takeover_requests: list[PeerTakeoverRequest] = []
        self.received_capability_ads: list[CapabilityAd] = []
        self.received_heartbeats: list[str] = []
        # Default responses
        self._delegation_response: DelegationGrant | DelegationDenial = make_grant()
        self._takeover_response: TakeoverResult = TakeoverResult(success=True, peer_id=robot_id)

    async def handle_delegation_request(
        self, request: DelegationRequest
    ) -> DelegationGrant | DelegationDenial:
        self.received_delegation_requests.append(request)
        return self._delegation_response

    async def handle_peer_takeover(self, request: PeerTakeoverRequest) -> TakeoverResult:
        self.received_takeover_requests.append(request)
        return self._takeover_response

    async def handle_capability_ad(self, ad: CapabilityAd) -> None:
        self.received_capability_ads.append(ad)

    async def handle_heartbeat(self, robot_id: str) -> None:
        self.received_heartbeats.append(robot_id)


# ---------------------------------------------------------------------------
# InProcessTransport Tests
# ---------------------------------------------------------------------------


class TestInProcessTransportRegistration:
    def test_register_node_increments_node_count(self) -> None:
        """node_count reflects the number of registered nodes."""
        transport = InProcessTransport()
        assert transport.node_count == 0
        transport.register_node("robot-a", FakeNode("robot-a"))
        assert transport.node_count == 1
        transport.register_node("robot-b", FakeNode("robot-b"))
        assert transport.node_count == 2

    def test_unregister_node_decrements_node_count(self) -> None:
        """Unregistering removes the node and reduces node_count."""
        transport = InProcessTransport()
        transport.register_node("robot-a", FakeNode("robot-a"))
        transport.unregister_node("robot-a")
        assert transport.node_count == 0

    def test_unregister_nonexistent_node_is_noop(self) -> None:
        """Unregistering an unknown robot_id should not raise."""
        transport = InProcessTransport()
        transport.unregister_node("ghost-robot")  # must not raise
        assert transport.node_count == 0


class TestInProcessTransportDelegation:
    @pytest.mark.asyncio
    async def test_send_delegation_request_routes_to_handler(self) -> None:
        """Handler receives the delegation request and transport returns its response."""
        transport = InProcessTransport()
        node = FakeNode("robot-b")
        grant = make_grant()
        node._delegation_response = grant
        transport.register_node("robot-b", node)

        req = make_delegation_request(executor_id="robot-b")
        result = await transport.send_delegation_request("robot-b", req)

        assert result == grant
        assert node.received_delegation_requests == [req]

    @pytest.mark.asyncio
    async def test_send_delegation_to_unregistered_returns_denial(self) -> None:
        """Sending to an unknown robot returns DelegationDenial."""
        transport = InProcessTransport()
        req = make_delegation_request(executor_id="ghost")
        result = await transport.send_delegation_request("ghost", req)

        assert isinstance(result, DelegationDenial)
        assert result.request_id == req.request_id

    @pytest.mark.asyncio
    async def test_unregister_node_stops_receiving_delegation(self) -> None:
        """After unregistering, sends to that robot_id return DelegationDenial."""
        transport = InProcessTransport()
        node = FakeNode("robot-b")
        transport.register_node("robot-b", node)
        transport.unregister_node("robot-b")

        req = make_delegation_request(executor_id="robot-b")
        result = await transport.send_delegation_request("robot-b", req)

        assert isinstance(result, DelegationDenial)
        assert node.received_delegation_requests == []


class TestInProcessTransportTakeover:
    @pytest.mark.asyncio
    async def test_send_peer_takeover_routes_to_handler(self) -> None:
        """Takeover request is delivered and response is returned."""
        transport = InProcessTransport()
        node = FakeNode("robot-b")
        transport.register_node("robot-b", node)

        req = make_takeover_request()
        result = await transport.send_peer_takeover("robot-b", req)

        assert result.success is True
        assert node.received_takeover_requests == [req]

    @pytest.mark.asyncio
    async def test_send_peer_takeover_to_unregistered_returns_failure(self) -> None:
        """Sending takeover to unknown robot returns failure TakeoverResult."""
        transport = InProcessTransport()
        req = make_takeover_request()
        result = await transport.send_peer_takeover("ghost", req)

        assert result.success is False
        assert result.error is not None


class TestInProcessTransportBroadcast:
    @pytest.mark.asyncio
    async def test_broadcast_capabilities_reaches_all_other_nodes(self) -> None:
        """All nodes except the sender receive the capability advertisement."""
        transport = InProcessTransport()
        node_a = FakeNode("robot-a")
        node_b = FakeNode("robot-b")
        node_c = FakeNode("robot-c")
        transport.register_node("robot-a", node_a)
        transport.register_node("robot-b", node_b)
        transport.register_node("robot-c", node_c)

        ad = make_capability_ad(robot_id="robot-a")
        await transport.broadcast_capabilities(ad)

        assert ad not in node_a.received_capability_ads  # sender not notified
        assert node_b.received_capability_ads == [ad]
        assert node_c.received_capability_ads == [ad]

    @pytest.mark.asyncio
    async def test_broadcast_capabilities_skips_nodes_without_handler(self) -> None:
        """Nodes lacking handle_capability_ad are silently skipped."""

        class MinimalNode:
            """Node with no handle_capability_ad method."""

            pass

        transport = InProcessTransport()
        transport.register_node("robot-min", MinimalNode())
        node_full = FakeNode("robot-full")
        transport.register_node("robot-full", node_full)

        ad = make_capability_ad(robot_id="robot-sender")
        await transport.broadcast_capabilities(ad)  # must not raise

        assert node_full.received_capability_ads == [ad]


class TestInProcessTransportHeartbeat:
    @pytest.mark.asyncio
    async def test_send_heartbeat_notifies_all_nodes(self) -> None:
        """All registered nodes with handle_heartbeat receive the heartbeat."""
        transport = InProcessTransport()
        node_a = FakeNode("robot-a")
        node_b = FakeNode("robot-b")
        transport.register_node("robot-a", node_a)
        transport.register_node("robot-b", node_b)

        await transport.send_heartbeat("robot-x")

        assert "robot-x" in node_a.received_heartbeats
        assert "robot-x" in node_b.received_heartbeats

    @pytest.mark.asyncio
    async def test_send_heartbeat_skips_nodes_without_handler(self) -> None:
        """Nodes lacking handle_heartbeat are silently skipped (no exception)."""

        class NoHeartbeatNode:
            pass

        transport = InProcessTransport()
        transport.register_node("robot-nh", NoHeartbeatNode())
        await transport.send_heartbeat("robot-a")  # must not raise


class TestInProcessTransportConcurrency:
    @pytest.mark.asyncio
    async def test_concurrent_sends_no_race(self) -> None:
        """Multiple concurrent sends complete without data corruption."""
        transport = InProcessTransport()
        node = FakeNode("robot-b")
        transport.register_node("robot-b", node)

        requests = [make_delegation_request(request_id=f"req-{i}") for i in range(20)]
        results = await asyncio.gather(
            *[transport.send_delegation_request("robot-b", req) for req in requests]
        )

        # All requests should reach the handler
        assert len(node.received_delegation_requests) == 20
        assert len(results) == 20


# ---------------------------------------------------------------------------
# MessagePriorityQueue Tests
# ---------------------------------------------------------------------------


class TestMessagePriorityQueueBasics:
    @pytest.mark.asyncio
    async def test_put_and_get_returns_message(self) -> None:
        """A single put followed by get returns the same message."""
        q: MessagePriorityQueue = MessagePriorityQueue()
        await q.put("hello", AlertPriority.NORMAL)
        result = await q.get()
        assert result == "hello"

    @pytest.mark.asyncio
    async def test_size_and_is_empty(self) -> None:
        """size and is_empty reflect the number of queued messages."""
        q: MessagePriorityQueue = MessagePriorityQueue()
        assert q.is_empty() is True
        assert q.size == 0

        await q.put("msg", AlertPriority.NORMAL)
        assert q.size == 1
        assert q.is_empty() is False

        await q.get()
        assert q.size == 0
        assert q.is_empty() is True

    @pytest.mark.asyncio
    async def test_fifo_within_same_priority(self) -> None:
        """Messages at the same priority level are dequeued FIFO."""
        q: MessagePriorityQueue = MessagePriorityQueue()
        for i in range(5):
            await q.put(i, AlertPriority.NORMAL)

        results = [await q.get() for _ in range(5)]
        assert results == [0, 1, 2, 3, 4]


class TestMessagePriorityQueueOrdering:
    @pytest.mark.asyncio
    async def test_critical_dequeued_before_normal(self) -> None:
        """CRITICAL messages are returned before NORMAL messages."""
        q: MessagePriorityQueue = MessagePriorityQueue()
        await q.put("normal-msg", AlertPriority.NORMAL)
        await q.put("critical-msg", AlertPriority.CRITICAL)

        first = await q.get()
        assert first == "critical-msg"

    @pytest.mark.asyncio
    async def test_high_dequeued_before_low(self) -> None:
        """HIGH messages are returned before LOW messages."""
        q: MessagePriorityQueue = MessagePriorityQueue()
        await q.put("low-msg", AlertPriority.LOW)
        await q.put("high-msg", AlertPriority.HIGH)

        first = await q.get()
        assert first == "high-msg"

    @pytest.mark.asyncio
    async def test_priority_order_critical_high_normal_low(self) -> None:
        """Full priority order: CRITICAL > HIGH > NORMAL > LOW."""
        q: MessagePriorityQueue = MessagePriorityQueue()
        await q.put("low", AlertPriority.LOW)
        await q.put("normal", AlertPriority.NORMAL)
        await q.put("high", AlertPriority.HIGH)
        await q.put("critical", AlertPriority.CRITICAL)

        results = [await q.get() for _ in range(4)]
        assert results == ["critical", "high", "normal", "low"]


class TestMessagePriorityQueueCapacity:
    @pytest.mark.asyncio
    async def test_low_priority_dropped_when_full(self) -> None:
        """LOW priority messages return False and are dropped when queue is full."""
        q: MessagePriorityQueue = MessagePriorityQueue(max_size=2)
        assert await q.put("msg1", AlertPriority.NORMAL) is True
        assert await q.put("msg2", AlertPriority.NORMAL) is True

        # Queue is now full; LOW should be dropped
        result = await q.put("low-dropped", AlertPriority.LOW)
        assert result is False
        assert q.size == 2  # size unchanged

    @pytest.mark.asyncio
    async def test_critical_accepted_when_full(self) -> None:
        """CRITICAL messages bypass the max_size cap."""
        q: MessagePriorityQueue = MessagePriorityQueue(max_size=2)
        await q.put("msg1", AlertPriority.NORMAL)
        await q.put("msg2", AlertPriority.NORMAL)

        result = await q.put("critical-bypass", AlertPriority.CRITICAL)
        assert result is True
        assert q.size == 3

    @pytest.mark.asyncio
    async def test_normal_accepted_when_full(self) -> None:
        """NORMAL messages bypass the cap (only LOW is dropped)."""
        q: MessagePriorityQueue = MessagePriorityQueue(max_size=1)
        await q.put("first", AlertPriority.NORMAL)

        result = await q.put("second", AlertPriority.NORMAL)
        assert result is True

    @pytest.mark.asyncio
    async def test_get_blocks_when_empty(self) -> None:
        """get() blocks until a message is available."""
        q: MessagePriorityQueue = MessagePriorityQueue()

        async def producer() -> None:
            await asyncio.sleep(0.05)
            await q.put("delayed", AlertPriority.NORMAL)

        asyncio.create_task(producer())

        # Should block briefly then return
        result = await asyncio.wait_for(q.get(), timeout=1.0)
        assert result == "delayed"
