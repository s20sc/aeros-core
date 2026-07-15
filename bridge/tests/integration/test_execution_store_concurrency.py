"""Regression: execution_store iteration race.

The bug: ``list(execution_store.values())`` iterates a dict that the
intent pipeline writes to concurrently. Under contention CPython raises
``RuntimeError: dictionary changed size during iteration``. The fix
adds a ``threading.Lock`` paired with the store so writers and the
canary metrics provider / shadow replay snapshot atomically.

This test drives the same code paths in two ways:

1. Hammer the lock from threads to prove the lock + snapshot pattern
   does not raise under heavy parallel writes + reads.
2. Drive the bridge's actual ``ShadowReplay`` against a populated store
   with a parallel writer running, to confirm the live integration
   point is also lock-protected.
"""

from __future__ import annotations

import asyncio
import threading

import pytest

from bridge.app.aeros.shadow_replay import ShadowReplay


def test_execution_store_lock_serialises_writers_and_iteration() -> None:
    """50 parallel writers + an iterator: snapshot succeeds, all 50 land."""
    store: dict[str, dict] = {}
    lock = threading.Lock()
    errors: list[BaseException] = []

    n_writers = 50
    iterations_per_reader = 100

    def writer(idx: int) -> None:
        try:
            with lock:
                store[f"k-{idx}"] = {"intent": {"i": idx}}
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    def reader() -> None:
        # Repeatedly snapshot the store; each snapshot iteration must
        # complete without "dictionary changed size during iteration".
        try:
            for _ in range(iterations_per_reader):
                with lock:
                    snapshot = list(store.values())
                # Iterate the local copy — never the live store.
                _ = [r.get("intent", {}).get("i") for r in snapshot]
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads: list[threading.Thread] = []
    for i in range(n_writers):
        threads.append(threading.Thread(target=writer, args=(i,)))
    threads.append(threading.Thread(target=reader))
    threads.append(threading.Thread(target=reader))

    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == [], f"unexpected exceptions: {errors!r}"
    assert len(store) == n_writers
    # Final snapshot must see every writer's entry.
    seen = {entry["intent"]["i"] for entry in store.values()}
    assert seen == set(range(n_writers))


def test_shadow_replay_snapshot_is_lock_safe_under_concurrent_writes() -> None:
    """Drive the real ShadowReplay against a populated store + a parallel
    writer; the replay's snapshot path must not raise.

    Without the lock, the writer's ``store[k] = v`` interleaves with the
    ``list(store.values())`` snapshot inside ``_last_n_intent_records_for``
    and CPython raises during the dict view iteration.
    """
    store: dict[str, dict] = {}
    lock = threading.Lock()

    # Pre-seed enough records so the replay has something to walk.
    for k in range(50):
        store[f"seed-{k}"] = {
            "intent": {
                "requested_capability": "manipulation.grasp",
                "proposed_skills": [{"capability": "manipulation.grasp"}],
            },
            "decision": {"final_verdict": "execute"},
            "execution_result": {"success": True},
        }

    replay = ShadowReplay(
        execution_store=store,
        n_runs=5,
        execution_store_lock=lock,
    )

    stop = threading.Event()
    errors: list[BaseException] = []

    def background_writer() -> None:
        i = 0
        try:
            while not stop.is_set():
                with lock:
                    store[f"live-{i}"] = {
                        "intent": {
                            "requested_capability": "manipulation.grasp",
                            "proposed_skills": [
                                {"capability": "manipulation.grasp"}
                            ],
                        },
                        "decision": {"final_verdict": "execute"},
                        "execution_result": {"success": True},
                    }
                i += 1
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    writer_thread = threading.Thread(target=background_writer, daemon=True)
    writer_thread.start()

    async def drive_replays() -> int:
        passes = 0
        for _ in range(20):
            result = await replay.run(
                capability="manipulation.grasp",
                target_version="1.1.0",
            )
            assert result.passed, f"replay reported failure: {result.summary}"
            passes += 1
        return passes

    try:
        passes = asyncio.run(drive_replays())
    finally:
        stop.set()
        writer_thread.join(timeout=5)

    assert errors == [], f"writer raised: {errors!r}"
    assert passes == 20
