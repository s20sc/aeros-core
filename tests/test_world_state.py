"""Tests for WorldStateStore."""

import threading

from aeros.runtime.world_state import WorldStateStore


def test_world_state_get_set():
    ws = WorldStateStore()
    ws.update("key1", "value1")
    assert ws.get("key1") == "value1"


def test_world_state_snapshot():
    ws = WorldStateStore()
    ws.update("a", 1)
    ws.update("b", 2)
    snap = ws.snapshot()
    assert snap == {"a": 1, "b": 2}


def test_world_state_subscribe():
    ws = WorldStateStore()
    calls: list[tuple[str, object, object]] = []

    def callback(key: str, old: object, new: object) -> None:
        calls.append((key, old, new))

    ws.subscribe("x", callback)
    ws.update("x", 10)
    assert len(calls) == 1
    assert calls[0] == ("x", None, 10)


def test_world_state_concurrent():
    ws = WorldStateStore()

    def writer(key: str, value: int) -> None:
        for i in range(100):
            ws.update(key, value + i)

    t1 = threading.Thread(target=writer, args=("counter", 0))
    t2 = threading.Thread(target=writer, args=("counter", 10000))
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    assert ws.get("counter") is not None
