"""Tests for perception layer components."""

import threading

import pytest

from aeros.interfaces import Position
from aeros.runtime.robot import MockRobot, MockRobotConfig
from aeros.runtime.world_state import WorldStateStore

# ---------------------------------------------------------------------------
# MockRobot perception tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mock_robot_initial_position(mock_robot: MockRobot) -> None:
    """MockRobot starts at origin."""
    pos = await mock_robot.get_position()
    assert pos == Position()


@pytest.mark.asyncio
async def test_mock_robot_is_healthy(mock_robot: MockRobot) -> None:
    """MockRobot reports healthy by default."""
    assert await mock_robot.is_healthy() is True


@pytest.mark.asyncio
async def test_mock_robot_move_updates_position(mock_robot: MockRobot) -> None:
    """MockRobot.move_to updates position."""
    target = Position(x=3.0, y=4.0)
    result = await mock_robot.move_to(target)
    assert result.success is True
    assert result.actual_position == target


@pytest.mark.asyncio
async def test_mock_robot_grasp_sets_object(mock_robot: MockRobot) -> None:
    """MockRobot.grasp returns success with object_id."""
    result = await mock_robot.grasp("cup")
    assert result.success is True
    assert result.object_id == "cup"


@pytest.mark.asyncio
async def test_mock_robot_release_clears_held(mock_robot: MockRobot) -> None:
    """MockRobot.release clears held object."""
    await mock_robot.grasp("cup")
    result = await mock_robot.release()
    assert result.success is True
    assert mock_robot._held_object is None


@pytest.mark.asyncio
async def test_mock_robot_custom_initial_position() -> None:
    """MockRobot accepts custom initial position."""
    pos = Position(x=1.0, y=2.0, z=3.0)
    robot = MockRobot(initial_position=pos)
    assert await robot.get_position() == pos


@pytest.mark.asyncio
async def test_mock_robot_configurable_failure() -> None:
    """MockRobot with success_rate=0 always fails."""
    robot = MockRobot(config=MockRobotConfig(success_rate=0.0, random_seed=42))
    result = await robot.move_to(Position(x=1.0))
    assert result.success is False


@pytest.mark.asyncio
async def test_mock_robot_stop(mock_robot: MockRobot) -> None:
    """MockRobot.stop does not raise."""
    await mock_robot.stop()


# ---------------------------------------------------------------------------
# WorldStateStore perception / subscription tests
# ---------------------------------------------------------------------------


def test_world_state_get_nonexistent_returns_none(world_state: WorldStateStore) -> None:
    """WorldStateStore.get returns None for keys never set."""
    assert world_state.get("never-set") is None


def test_world_state_update_and_get(world_state: WorldStateStore) -> None:
    """WorldStateStore.update followed by get returns the new value."""
    world_state.update("key1", "value1")
    assert world_state.get("key1") == "value1"


def test_world_state_snapshot_includes_all_keys(world_state: WorldStateStore) -> None:
    """WorldStateStore.snapshot returns all key-value pairs."""
    world_state.update("a", 1)
    world_state.update("b", "two")
    world_state.update("c", 3.0)
    snap = world_state.snapshot()
    assert snap == {"a": 1, "b": "two", "c": 3.0}


def test_world_state_snapshot_is_copy(world_state: WorldStateStore) -> None:
    """WorldStateStore.snapshot returns a shallow copy."""
    world_state.update("immutable_key", 42)
    snap = world_state.snapshot()
    snap["immutable_key"] = 999
    assert world_state.get("immutable_key") == 42


def test_world_state_subscribe_called_on_change(world_state: WorldStateStore) -> None:
    """WorldStateStore.subscribe callback is invoked on update."""
    calls: list[tuple[str, object, object]] = []

    def cb(key: str, old: object, new: object) -> None:
        calls.append((key, old, new))

    world_state.subscribe("temp", cb)
    world_state.update("temp", 25)
    assert len(calls) == 1
    assert calls[0] == ("temp", None, 25)


def test_world_state_subscribe_no_call_on_same_value(world_state: WorldStateStore) -> None:
    """Callback is NOT invoked when value is unchanged."""
    calls: list[tuple[str, object, object]] = []

    def cb(key: str, old: object, new: object) -> None:
        calls.append((key, old, new))

    world_state.update("static", 42)
    world_state.subscribe("static", cb)
    world_state.update("static", 42)
    assert len(calls) == 0


def test_world_state_subscribe_multiple_callbacks(world_state: WorldStateStore) -> None:
    """WorldStateStore supports multiple callbacks per key."""
    calls_a: list[object] = []
    calls_b: list[object] = []

    world_state.subscribe("multi", lambda k, o, n: calls_a.append(n))
    world_state.subscribe("multi", lambda k, o, n: calls_b.append(n))
    world_state.update("multi", 100)
    assert calls_a == [100]
    assert calls_b == [100]


def test_world_state_subscribe_different_keys_independent(world_state: WorldStateStore) -> None:
    """Subscription on key A is not triggered by update to key B."""
    calls: list[str] = []
    world_state.subscribe("key_a", lambda k, o, n: calls.append(k))
    world_state.update("key_b", 999)
    assert calls == []


def test_world_state_concurrent_updates(world_state: WorldStateStore) -> None:
    """WorldStateStore handles concurrent updates from multiple threads."""
    barrier = threading.Barrier(5)

    def writer(thread_id: int) -> None:
        barrier.wait()
        for i in range(50):
            world_state.update(f"t{thread_id}", i)

    threads = [threading.Thread(target=writer, args=(i,)) for i in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


def test_world_state_update_overwrites_previous(world_state: WorldStateStore) -> None:
    """WorldStateStore.update overwrites previous value and notifies."""
    values: list[tuple[object, object]] = []
    world_state.subscribe("counter", lambda k, o, n: values.append((o, n)))
    world_state.update("counter", 1)
    world_state.update("counter", 2)
    world_state.update("counter", 3)
    assert values == [(None, 1), (1, 2), (2, 3)]


def test_world_state_snapshot_empty_is_empty_dict(world_state: WorldStateStore) -> None:
    """WorldStateStore.snapshot returns {} when no keys are set."""
    assert world_state.snapshot() == {}
