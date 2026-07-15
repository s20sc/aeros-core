"""— MuJoCo handle access from to_thread races mj_step.

The bug: ECM v2 paths (``_collect_obstacles`` in navigate, IK in
grasp_and_place) read ``rt.data.geom_xpos`` / mutate ``rt.data`` for
forward kinematics from a worker thread without acquiring
``rt._lock``. The main thread's ``rt.step()`` mutates the same arrays.
The result is occasionally-incoherent reads and, under enough
contention, a hard MuJoCo crash inside ``mj_step``.

The fix wraps the ``to_thread`` worker's ``rt.*`` access in
``with rt._lock:`` so the worker waits for any in-flight step to
complete before reading.

This test stands in for the real MuJoCo flow with a stub runtime that
mimics the ``_lock`` + ``data`` shape. It asserts that:
  * ``_collect_obstacles`` acquires ``rt._lock`` before reading.
  * The locked read does not race a parallel writer that would
    otherwise corrupt the snapshot.
"""

from __future__ import annotations

import threading
from typing import Any

import pytest
from bridge.app.ecm.navigate import _collect_obstacles


class _StubRT:
    """Mimics MuJoCoRuntime's locking surface without requiring mujoco."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        # Geom positions the "stepper" mutates from the main thread.
        self.geom_xpos = [[0.0, 0.0, 0.0]]


def test_collect_obstacles_acquires_rt_lock_when_present(monkeypatch) -> None:
    """``obstacles_from_mujoco`` must run under ``rt._lock``."""
    rt = _StubRT()
    seen_under_lock: list[bool] = []

    def fake_obstacles_from_mujoco(handle: Any) -> list:
        # Record whether the lock is held when this is invoked. RLock's
        # ``locked()`` is not cleanly available, but we can probe by
        # trying a non-blocking acquire: if it succeeds, no other
        # acquirer holds it; if it fails, someone (us) does.
        # An RLock allows the same thread to re-acquire, which would
        # always succeed — instead, spawn a probe thread.
        held = threading.Event()

        def _probe() -> None:
            if not handle._lock.acquire(blocking=False):
                held.set()
            else:
                handle._lock.release()

        t = threading.Thread(target=_probe)
        t.start()
        t.join()
        seen_under_lock.append(held.is_set())
        return []

    import bridge.app.ecm.navigate as nav_mod

    import aeros.navigation.mujoco_source as src_mod

    monkeypatch.setattr(src_mod, "obstacles_from_mujoco", fake_obstacles_from_mujoco)
    # _collect_obstacles imports inside the function body; monkeypatch
    # the source-of-truth module path.
    monkeypatch.setattr(
        nav_mod,
        "_collect_obstacles",
        nav_mod._collect_obstacles,  # rebind so tests can call it
    )

    out = _collect_obstacles(rt=rt, runtime_obstacles=[])
    assert out == []
    assert seen_under_lock == [True], (
        f"expected obstacles_from_mujoco to run under rt._lock, got held-states {seen_under_lock}"
    )


def test_collect_obstacles_no_crash_when_rt_has_no_lock(monkeypatch) -> None:
    """A stub ``rt`` without ``_lock`` falls through unlocked rather than
    crashing — preserves the pre- behaviour for non-sim test paths.
    """

    class _LocklessRT:
        pass

    import aeros.navigation.mujoco_source as src_mod

    monkeypatch.setattr(src_mod, "obstacles_from_mujoco", lambda _rt: ["fake-obstacle"])

    obstacles = _collect_obstacles(rt=_LocklessRT(), runtime_obstacles=[])
    assert obstacles == ["fake-obstacle"]


def test_collect_obstacles_under_lock_is_consistent_with_concurrent_writer() -> None:
    """A reader under the lock observes a coherent snapshot even when a
    parallel "stepper" thread is mutating ``rt.geom_xpos`` between reads.

    Without the lock, the read in ``obstacles_from_mujoco`` would
    interleave with the write and could observe a torn array. Holding
    ``rt._lock`` for the read makes the snapshot atomic.
    """
    rt = _StubRT()
    rt.geom_xpos = [[float(i), float(i), float(i)] for i in range(50)]

    stop = threading.Event()
    snapshots: list[list[list[float]]] = []
    snapshots_lock = threading.Lock()
    errors: list[BaseException] = []

    def stepper() -> None:
        # Continuously mutate geom_xpos. Holds rt._lock so the read side
        # has to wait for a step to finish before seeing geom_xpos.
        flip = 0
        try:
            while not stop.is_set():
                with rt._lock:
                    for i in range(len(rt.geom_xpos)):
                        rt.geom_xpos[i] = [
                            float(i + flip),
                            float(i + flip),
                            float(i + flip),
                        ]
                flip = 1 - flip
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    def fake_reader(_rt) -> list:
        # Snapshot under the lock; every row must agree on the same flip.
        copy = [list(row) for row in _rt.geom_xpos]
        return copy

    import aeros.navigation.mujoco_source as src_mod

    src_mod_orig = src_mod.obstacles_from_mujoco
    src_mod.obstacles_from_mujoco = fake_reader  # type: ignore[assignment]

    stepper_t = threading.Thread(target=stepper)
    stepper_t.start()

    try:
        for _ in range(50):
            snap = _collect_obstacles(rt=rt, runtime_obstacles=[])
            with snapshots_lock:
                snapshots.append(snap)
    finally:
        stop.set()
        stepper_t.join(timeout=5)
        src_mod.obstacles_from_mujoco = src_mod_orig  # type: ignore[assignment]

    assert errors == [], f"stepper raised: {errors!r}"
    # Every snapshot should have rows that all agree on the same flip
    # value: row[i] should equal [i+f, i+f, i+f] for some f in {0,1}.
    for snap in snapshots:
        if not snap:
            continue
        first_offset = snap[0][0] - 0
        for i, row in enumerate(snap):
            expected = [float(i) + first_offset] * 3
            assert row == expected, (
                f"torn snapshot at row {i}: row={row} expected={expected} "
                f"first_offset={first_offset}"
            )
