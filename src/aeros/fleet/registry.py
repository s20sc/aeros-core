"""Fleet registry: tracks robots and their advertised capabilities.

FleetRegistry is the source of truth for which robots are online and what
they can do.  CapabilityAdvertiser handles the periodic broadcast cycle
that keeps peers up-to-date.
"""

from __future__ import annotations

import asyncio
import time
import warnings
from typing import Any

from aeros.fleet.interfaces import FleetTransport, IFleetRegistry
from aeros.fleet.types import (
    CapabilityAd,
    FleetSnapshot,
    RobotRecord,
    RobotStatus,
)


def _replace(record: RobotRecord, **kwargs: Any) -> RobotRecord:
    """Return a new RobotRecord with selected fields overridden. No mutation."""
    return RobotRecord(
        robot_id=kwargs.get("robot_id", record.robot_id),
        address=kwargs.get("address", record.address),
        port=kwargs.get("port", record.port),
        capabilities=kwargs.get("capabilities", record.capabilities),
        status=kwargs.get("status", record.status),
        last_heartbeat=kwargs.get("last_heartbeat", record.last_heartbeat),
        metadata=kwargs.get("metadata", record.metadata),
    )


class FleetRegistry(IFleetRegistry):
    """In-memory registry of all robots in the fleet.

    All mutations produce new frozen RobotRecord instances.
    An asyncio.Lock guards the internal dict for concurrent coroutines.
    """

    def __init__(self) -> None:
        self._robots: dict[str, RobotRecord] = {}
        self._lock = asyncio.Lock()
        self._heartbeat_timeout: float = 30.0

    # ------------------------------------------------------------------
    # IFleetRegistry — synchronous compatibility shims
    #
    # WARNING: These methods access _robots without holding _lock.
    # They are NOT thread-safe and NOT safe for concurrent coroutines.
    # They exist only to satisfy the IFleetRegistry ABC for synchronous
    # callers (e.g., PeerTakeoverCoordinator.find_peer).
    # Prefer the async_* equivalents (async_register, async_get,
    # async_snapshot, find_capable) for all async code paths.
    # ------------------------------------------------------------------

    def register(self, record: RobotRecord) -> None:
        """Synchronous shim required by IFleetRegistry.  Prefer async_register().

        Not lock-protected — do not call concurrently with async mutations.
        """
        warnings.warn(
            "FleetRegistry.register() is a synchronous shim without lock protection. "
            "Use async_register() in async contexts.",
            stacklevel=2,
            category=RuntimeWarning,
        )
        self._robots[record.robot_id] = record

    def deregister(self, robot_id: str) -> None:
        """Synchronous shim required by IFleetRegistry.

        Not lock-protected — do not call concurrently with async mutations.
        """
        warnings.warn(
            "FleetRegistry.deregister() is a synchronous shim without lock protection. "
            "Use async_unregister() in async contexts.",
            stacklevel=2,
            category=RuntimeWarning,
        )
        self._robots.pop(robot_id, None)

    def get(self, robot_id: str) -> RobotRecord | None:
        """Return the record for robot_id (synchronous, required by IFleetRegistry).

        Not lock-protected — do not call concurrently with async mutations.
        """
        warnings.warn(
            "FleetRegistry.get() is a synchronous shim without lock protection. "
            "Use async_get() in async contexts.",
            stacklevel=2,
            category=RuntimeWarning,
        )
        return self._robots.get(robot_id)

    def all_robots(self) -> tuple[RobotRecord, ...]:
        """Return immutable snapshot of all robots.

        Not lock-protected — do not call concurrently with async mutations.
        """
        warnings.warn(
            "FleetRegistry.all_robots() is a synchronous shim without lock protection. "
            "Use async_snapshot() in async contexts.",
            stacklevel=2,
            category=RuntimeWarning,
        )
        return tuple(self._robots.values())

    def robots_with_capability(self, capability: str) -> tuple[RobotRecord, ...]:
        """Return robots advertising capability that are not OFFLINE/UNREACHABLE.

        Not lock-protected — do not call concurrently with async mutations.
        """
        return tuple(
            r
            for r in self._robots.values()
            if capability in r.capabilities
            and r.status not in (RobotStatus.OFFLINE, RobotStatus.UNREACHABLE)
        )

    def snapshot(self) -> FleetSnapshot:
        """Return a point-in-time fleet snapshot (synchronous version).

        Not lock-protected — do not call concurrently with async mutations.
        """
        warnings.warn(
            "FleetRegistry.snapshot() is a synchronous shim without lock protection. "
            "Use async_snapshot() in async contexts.",
            stacklevel=2,
            category=RuntimeWarning,
        )
        return FleetSnapshot(
            robots=tuple(self._robots.values()),
            timestamp=str(time.time()),
        )

    # ------------------------------------------------------------------
    # Async API — primary interface for fleet coroutines
    # ------------------------------------------------------------------

    async def async_register(
        self,
        robot_id: str,
        address: str = "",
        port: int = 0,
        capabilities: frozenset[str] = frozenset(),
    ) -> RobotRecord:
        """Register or update a robot; returns the new RobotRecord."""
        async with self._lock:
            existing = self._robots.get(robot_id)
            if existing is not None:
                # Keep last_heartbeat and status; update capabilities/address/port
                record = _replace(
                    existing,
                    address=address or existing.address,
                    port=port or existing.port,
                    capabilities=capabilities if capabilities else existing.capabilities,
                )
            else:
                record = RobotRecord(
                    robot_id=robot_id,
                    address=address,
                    port=port,
                    capabilities=capabilities,
                    status=RobotStatus.ONLINE,
                    last_heartbeat=time.time(),
                )
            self._robots[robot_id] = record
            return record

    async def async_unregister(self, robot_id: str) -> None:
        """Remove robot from the registry."""
        async with self._lock:
            self._robots.pop(robot_id, None)

    async def heartbeat(self, robot_id: str) -> None:
        """Update last_heartbeat timestamp for an existing robot."""
        async with self._lock:
            existing = self._robots.get(robot_id)
            if existing is None:
                return
            self._robots[robot_id] = _replace(existing, last_heartbeat=time.time())

    async def update_capabilities(self, robot_id: str, capabilities: frozenset[str]) -> None:
        """Replace the capability set of a robot."""
        async with self._lock:
            existing = self._robots.get(robot_id)
            if existing is None:
                return
            self._robots[robot_id] = _replace(existing, capabilities=capabilities)

    async def update_status(self, robot_id: str, status: RobotStatus) -> None:
        """Change a robot's operational status."""
        async with self._lock:
            existing = self._robots.get(robot_id)
            if existing is None:
                return
            self._robots[robot_id] = _replace(existing, status=status)

    async def find_capable(
        self, capability: str, exclude: set[str] | None = None
    ) -> list[RobotRecord]:
        """Return ONLINE robots with the given capability, optionally excluding IDs."""
        exclude = exclude or set()
        async with self._lock:
            return [
                r
                for r in self._robots.values()
                if capability in r.capabilities
                and r.status == RobotStatus.ONLINE
                and r.robot_id not in exclude
            ]

    async def async_get(self, robot_id: str) -> RobotRecord | None:
        """Return the record for robot_id (async, lock-protected), or None."""
        async with self._lock:
            return self._robots.get(robot_id)

    async def get_status(self, robot_id: str) -> RobotStatus | None:
        """Return current status for robot_id, or None if not registered."""
        async with self._lock:
            record = self._robots.get(robot_id)
            return record.status if record is not None else None

    async def async_snapshot(self) -> FleetSnapshot:
        """Return a locked point-in-time snapshot of the fleet."""
        async with self._lock:
            return FleetSnapshot(
                robots=tuple(self._robots.values()),
                timestamp=str(time.time()),
            )

    async def check_heartbeats(self) -> list[str]:
        """Mark robots with expired heartbeats as UNREACHABLE; return their IDs."""
        now = time.time()
        marked: list[str] = []
        async with self._lock:
            for robot_id, record in list(self._robots.items()):
                if record.status in (RobotStatus.OFFLINE, RobotStatus.UNREACHABLE):
                    continue
                age = now - record.last_heartbeat
                if age > self._heartbeat_timeout:
                    self._robots[robot_id] = _replace(record, status=RobotStatus.UNREACHABLE)
                    marked.append(robot_id)
        return marked

    @property
    def robot_count(self) -> int:
        """Number of robots currently registered."""
        return len(self._robots)


class CapabilityAdvertiser:
    """Periodically broadcasts this robot's capabilities to peers.

    On start() a background task fires advertise_now() every `interval` seconds.
    Call stop() to cancel the task gracefully.
    """

    def __init__(
        self,
        robot_id: str,
        registry: FleetRegistry,
        transport: FleetTransport | None = None,
        interval: float = 30.0,
    ) -> None:
        self._robot_id = robot_id
        self._registry = registry
        self._transport = transport
        self._interval = interval
        self._task: asyncio.Task[None] | None = None

    async def advertise_now(self) -> None:
        """Build a CapabilityAd from current registry state and broadcast it."""
        if self._transport is None:
            return
        record = await self._registry.async_get(self._robot_id)
        caps = record.capabilities if record is not None else frozenset()
        ad = CapabilityAd(
            robot_id=self._robot_id,
            capabilities=caps,
            timestamp=str(time.time()),
        )
        await self._transport.broadcast_capabilities(ad)

    async def _loop(self) -> None:
        """Background loop: advertise at fixed interval until cancelled."""
        try:
            while True:
                await self.advertise_now()
                await asyncio.sleep(self._interval)
        except asyncio.CancelledError:
            pass

    async def start(self) -> None:
        """Start the periodic advertisement background task."""
        if self._task is not None and not self._task.done():
            return  # already running
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        """Cancel the background task and wait for it to finish."""
        if self._task is None or self._task.done():
            return
        self._task.cancel()
        try:
            await self._task
        except asyncio.CancelledError:
            pass
        self._task = None
