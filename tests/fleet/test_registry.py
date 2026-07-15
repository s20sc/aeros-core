"""Tests for FleetRegistry and CapabilityAdvertiser.

Covers: registration, heartbeat, capability queries, status updates,
snapshot, heartbeat timeout detection, concurrency, immutability,
and advertiser lifecycle.
"""

from __future__ import annotations

import asyncio
import warnings
from unittest.mock import AsyncMock

import pytest

from aeros.fleet.registry import CapabilityAdvertiser, FleetRegistry
from aeros.fleet.types import CapabilityAd, RobotRecord, RobotStatus

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

CAPS_A = frozenset({"navigate", "pick"})
CAPS_B = frozenset({"scan"})


async def make_robot(
    registry: FleetRegistry,
    robot_id: str = "r1",
    caps: frozenset[str] = CAPS_A,
) -> RobotRecord:
    return await registry.async_register(
        robot_id, address="127.0.0.1", port=5000, capabilities=caps
    )


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_register_creates_robot_record() -> None:
    """register returns a RobotRecord with the supplied fields."""
    registry = FleetRegistry()
    record = await make_robot(registry)

    assert record.robot_id == "r1"
    assert record.address == "127.0.0.1"
    assert record.port == 5000
    assert record.capabilities == CAPS_A
    assert record.status == RobotStatus.ONLINE


@pytest.mark.asyncio
async def test_register_duplicate_updates_capabilities() -> None:
    """Re-registering an existing robot updates its capabilities."""
    registry = FleetRegistry()
    await make_robot(registry, caps=CAPS_A)
    updated = await registry.async_register("r1", capabilities=CAPS_B)

    assert updated.capabilities == CAPS_B
    assert registry.robot_count == 1


@pytest.mark.asyncio
async def test_unregister_removes_robot() -> None:
    """Unregistering removes the robot from the registry."""
    registry = FleetRegistry()
    await make_robot(registry)
    await registry.async_unregister("r1")

    assert await registry.async_get("r1") is None
    assert registry.robot_count == 0


@pytest.mark.asyncio
async def test_unregister_nonexistent_is_noop() -> None:
    """Unregistering an unknown robot_id raises no error."""
    registry = FleetRegistry()
    await registry.async_unregister("ghost")  # should not raise


# ---------------------------------------------------------------------------
# Heartbeat
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_heartbeat_updates_timestamp() -> None:
    """heartbeat() advances last_heartbeat."""
    registry = FleetRegistry()
    before = await make_robot(registry)
    old_ts = before.last_heartbeat

    # Small sleep to ensure monotonic time advance
    await asyncio.sleep(0.01)
    await registry.heartbeat("r1")

    after = await registry.async_get("r1")
    assert after is not None
    assert after.last_heartbeat > old_ts


@pytest.mark.asyncio
async def test_heartbeat_nonexistent_is_noop() -> None:
    """heartbeat() on unknown robot raises no error."""
    registry = FleetRegistry()
    await registry.heartbeat("ghost")  # should not raise


# ---------------------------------------------------------------------------
# find_capable
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_find_capable_returns_matching_online_robots() -> None:
    """find_capable returns ONLINE robots that have the capability."""
    registry = FleetRegistry()
    await registry.async_register("r1", capabilities=frozenset({"navigate"}))
    await registry.async_register("r2", capabilities=frozenset({"scan"}))

    result = await registry.find_capable("navigate")
    ids = {r.robot_id for r in result}
    assert ids == {"r1"}


@pytest.mark.asyncio
async def test_find_capable_excludes_specified_ids() -> None:
    """find_capable respects the exclude set."""
    registry = FleetRegistry()
    await registry.async_register("r1", capabilities=frozenset({"navigate"}))
    await registry.async_register("r2", capabilities=frozenset({"navigate"}))

    result = await registry.find_capable("navigate", exclude={"r1"})
    ids = {r.robot_id for r in result}
    assert "r1" not in ids
    assert "r2" in ids


@pytest.mark.asyncio
async def test_find_capable_nonexistent_returns_empty() -> None:
    """find_capable returns empty list when no robot has the capability."""
    registry = FleetRegistry()
    await registry.async_register("r1", capabilities=frozenset({"pick"}))

    result = await registry.find_capable("fly")
    assert result == []


@pytest.mark.asyncio
async def test_find_capable_skips_non_online() -> None:
    """find_capable only returns ONLINE robots, not BUSY/DEGRADED/UNREACHABLE."""
    registry = FleetRegistry()
    await registry.async_register("r1", capabilities=frozenset({"navigate"}))
    await registry.update_status("r1", RobotStatus.BUSY)

    result = await registry.find_capable("navigate")
    assert result == []


# ---------------------------------------------------------------------------
# get / get_status
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_get_returns_record() -> None:
    """get() returns the correct RobotRecord."""
    registry = FleetRegistry()
    await make_robot(registry)
    record = await registry.async_get("r1")
    assert record is not None
    assert record.robot_id == "r1"


@pytest.mark.asyncio
async def test_get_nonexistent_returns_none() -> None:
    """get() returns None for unknown robot_id."""
    registry = FleetRegistry()
    assert await registry.async_get("ghost") is None


# ---------------------------------------------------------------------------
# update_status / update_capabilities
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_update_status_changes_robot_status() -> None:
    """update_status persists the new status."""
    registry = FleetRegistry()
    await make_robot(registry)
    await registry.update_status("r1", RobotStatus.BUSY)

    status = await registry.get_status("r1")
    assert status == RobotStatus.BUSY


@pytest.mark.asyncio
async def test_update_capabilities_replaces_capability_set() -> None:
    """update_capabilities replaces existing capabilities."""
    registry = FleetRegistry()
    await make_robot(registry, caps=CAPS_A)
    await registry.update_capabilities("r1", CAPS_B)

    record = await registry.async_get("r1")
    assert record is not None
    assert record.capabilities == CAPS_B


# ---------------------------------------------------------------------------
# snapshot
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_snapshot_contains_all_robots() -> None:
    """async_snapshot() returns a FleetSnapshot with every registered robot."""
    registry = FleetRegistry()
    await registry.async_register("r1", capabilities=frozenset({"a"}))
    await registry.async_register("r2", capabilities=frozenset({"b"}))

    snap = await registry.async_snapshot()
    ids = {r.robot_id for r in snap.robots}
    assert ids == {"r1", "r2"}
    assert snap.timestamp != ""


# ---------------------------------------------------------------------------
# robot_count
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_robot_count_is_correct() -> None:
    """robot_count reflects the number of registered robots."""
    registry = FleetRegistry()
    assert registry.robot_count == 0
    await make_robot(registry, "r1")
    await make_robot(registry, "r2")
    assert registry.robot_count == 2
    await registry.async_unregister("r1")
    assert registry.robot_count == 1


# ---------------------------------------------------------------------------
# check_heartbeats
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_check_heartbeats_marks_stale_as_unreachable() -> None:
    """check_heartbeats marks robots whose heartbeat exceeded the timeout."""
    registry = FleetRegistry()
    registry._heartbeat_timeout = 0.0  # every robot is instantly stale
    await make_robot(registry, "r1")

    marked = await registry.check_heartbeats()
    assert "r1" in marked

    status = await registry.get_status("r1")
    assert status == RobotStatus.UNREACHABLE


@pytest.mark.asyncio
async def test_check_heartbeats_does_not_affect_recent() -> None:
    """check_heartbeats leaves robots with fresh heartbeats alone."""
    registry = FleetRegistry()
    registry._heartbeat_timeout = 9999.0  # never times out
    await make_robot(registry, "r1")

    marked = await registry.check_heartbeats()
    assert marked == []

    status = await registry.get_status("r1")
    assert status == RobotStatus.ONLINE


@pytest.mark.asyncio
async def test_check_heartbeats_skips_already_offline() -> None:
    """check_heartbeats does not re-mark OFFLINE or already UNREACHABLE robots."""
    registry = FleetRegistry()
    registry._heartbeat_timeout = 0.0
    await make_robot(registry, "r1")
    await registry.update_status("r1", RobotStatus.OFFLINE)

    marked = await registry.check_heartbeats()
    assert "r1" not in marked


# ---------------------------------------------------------------------------
# Concurrency
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_concurrent_register_and_heartbeat_no_race() -> None:
    """Concurrent register and heartbeat calls do not cause data races."""
    registry = FleetRegistry()

    async def reg(i: int) -> None:
        await registry.async_register(f"r{i}", capabilities=frozenset({f"cap{i}"}))

    async def hb(i: int) -> None:
        await registry.heartbeat(f"r{i}")

    # Register 20 robots concurrently, then heartbeat all concurrently
    await asyncio.gather(*[reg(i) for i in range(20)])
    await asyncio.gather(*[hb(i) for i in range(20)])

    assert registry.robot_count == 20


# ---------------------------------------------------------------------------
# Immutability
# ---------------------------------------------------------------------------


def test_robot_record_is_frozen() -> None:
    """RobotRecord is a frozen dataclass — mutation raises FrozenInstanceError."""
    record = RobotRecord(robot_id="r1")
    with pytest.raises(AttributeError):
        record.robot_id = "mutated"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# CapabilityAdvertiser lifecycle
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_advertiser_start_stop_lifecycle() -> None:
    """start() creates a background task; stop() cancels it cleanly."""
    registry = FleetRegistry()
    await make_robot(registry, caps=frozenset({"navigate"}))

    transport = AsyncMock()
    transport.broadcast_capabilities = AsyncMock(return_value=None)

    advertiser = CapabilityAdvertiser(
        robot_id="r1",
        registry=registry,
        transport=transport,
        interval=9999.0,  # prevent auto-firing during test
    )

    await advertiser.start()
    assert advertiser._task is not None
    assert not advertiser._task.done()

    await advertiser.stop()
    assert advertiser._task is None


@pytest.mark.asyncio
async def test_advertiser_advertise_now_calls_transport() -> None:
    """advertise_now() invokes transport.broadcast_capabilities once."""
    registry = FleetRegistry()
    await make_robot(registry, caps=frozenset({"pick"}))

    transport = AsyncMock()
    transport.broadcast_capabilities = AsyncMock(return_value=None)

    advertiser = CapabilityAdvertiser(
        robot_id="r1",
        registry=registry,
        transport=transport,
        interval=9999.0,
    )

    await advertiser.advertise_now()
    transport.broadcast_capabilities.assert_awaited_once()
    call_arg: CapabilityAd = transport.broadcast_capabilities.call_args[0][0]
    assert call_arg.robot_id == "r1"
    assert "pick" in call_arg.capabilities


@pytest.mark.asyncio
async def test_advertiser_no_transport_is_noop() -> None:
    """advertise_now() with no transport does not raise."""
    registry = FleetRegistry()
    await make_robot(registry)

    advertiser = CapabilityAdvertiser(
        robot_id="r1",
        registry=registry,
        transport=None,
    )
    await advertiser.advertise_now()  # should not raise


@pytest.mark.asyncio
async def test_advertiser_start_idempotent() -> None:
    """Calling start() twice does not create a second task."""
    registry = FleetRegistry()
    await make_robot(registry)

    advertiser = CapabilityAdvertiser(
        robot_id="r1",
        registry=registry,
        transport=None,
        interval=9999.0,
    )

    await advertiser.start()
    first_task = advertiser._task

    await advertiser.start()
    assert advertiser._task is first_task  # same task object

    await advertiser.stop()


# ---------------------------------------------------------------------------
# Regression tests — sync shims must emit RuntimeWarning
# ---------------------------------------------------------------------------


def test_sync_register_emits_runtime_warning() -> None:
    """FleetRegistry.register() (sync shim) must emit a RuntimeWarning."""
    registry = FleetRegistry()
    record = RobotRecord(robot_id="r-warn", capabilities=frozenset({"nav"}))

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        registry.register(record)
        assert len(w) == 1
        assert issubclass(w[0].category, RuntimeWarning)
        assert "lock" in str(w[0].message).lower()


def test_sync_deregister_emits_runtime_warning() -> None:
    """FleetRegistry.deregister() (sync shim) must emit a RuntimeWarning."""
    registry = FleetRegistry()

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        registry.deregister("ghost")
        assert len(w) == 1
        assert issubclass(w[0].category, RuntimeWarning)


def test_sync_get_emits_runtime_warning() -> None:
    """FleetRegistry.get() (sync shim) must emit a RuntimeWarning."""
    registry = FleetRegistry()

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        result = registry.get("ghost")
        assert result is None
        assert len(w) == 1
        assert issubclass(w[0].category, RuntimeWarning)


def test_sync_all_robots_emits_runtime_warning() -> None:
    """FleetRegistry.all_robots() (sync shim) must emit a RuntimeWarning."""
    registry = FleetRegistry()

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        result = registry.all_robots()
        assert result == ()
        assert len(w) == 1
        assert issubclass(w[0].category, RuntimeWarning)


def test_sync_snapshot_emits_runtime_warning() -> None:
    """FleetRegistry.snapshot() (sync shim) must emit a RuntimeWarning."""
    registry = FleetRegistry()

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        snap = registry.snapshot()
        assert snap.robots == ()
        assert len(w) == 1
        assert issubclass(w[0].category, RuntimeWarning)


def test_robots_with_capability_does_not_emit_warning() -> None:
    """robots_with_capability() is used by async code internally; it has no warning."""
    registry = FleetRegistry()

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        result = registry.robots_with_capability("nav")
        assert result == ()
        # This method is not a legacy shim — no warning should be emitted
        assert len(w) == 0
