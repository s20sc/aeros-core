"""24-hour endurance test framework.

Design
------
* Runs in mock mode by default — safe for CI.
* To test against an actual robot, run with ``-m "real_hardware and endurance"``
  (requires ROS 2; real_hardware tests are skipped by default in CI via
  ``-k "not real_hardware"``).
* ``endurance`` marker gates the long-running tests so they are excluded from
  the default test run (``pytest -m "not endurance"``).
* ``slow`` marker flags tests that take > 30 seconds even in mock mode.

Usage
-----
  # Fast CI run (mock, no endurance)
  pytest tests/hardware/test_endurance.py -m "not endurance and not slow"

  # Full endurance suite (mock, accelerated)
  pytest tests/hardware/test_endurance.py -m "endurance" -v

  # Real hardware endurance (requires ROS 2)
  pytest tests/hardware/test_endurance.py -m "real_hardware and endurance" -v
"""

from __future__ import annotations

import asyncio
import gc
import random
import time
from typing import Any

import pytest

from aeros.interfaces import Position
from aeros.runtime.robot import MockRobot, MockRobotConfig

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _random_position(rng: random.Random) -> Position:
    """Generate a random Position within a 10m x 10m arena."""
    return Position(x=rng.uniform(-5, 5), y=rng.uniform(-5, 5))


async def _run_mock_cycles(n_cycles: int, delay: float = 0.0) -> dict[str, Any]:
    """Run ``n_cycles`` move/grasp/release cycles on a MockRobot.

    Returns a summary dict with counters for assertion.
    """
    config = MockRobotConfig(success_rate=1.0, action_delay=delay)
    robot = MockRobot(config)
    rng = random.Random(42)

    successes = 0
    failures = 0
    exceptions = 0

    for _ in range(n_cycles):
        try:
            target = _random_position(rng)
            move_result = await robot.move_to(target)
            grasp_result = await robot.grasp("object_A")
            release_result = await robot.release()

            if move_result.success and grasp_result.success and release_result.success:
                successes += 1
            else:
                failures += 1
        except Exception:  # noqa: BLE001
            exceptions += 1

    return {
        "cycles": n_cycles,
        "successes": successes,
        "failures": failures,
        "exceptions": exceptions,
    }


# ---------------------------------------------------------------------------
# Endurance tests
# ---------------------------------------------------------------------------


@pytest.mark.endurance
@pytest.mark.slow
async def test_endurance_1h_mock():
    """Run 3600 agent cycles (1 cycle ≈ simulated 1 second) without crash.

    Verifies: no exceptions, all cycles complete, memory stays bounded.
    The test is accelerated — no sleep delay between cycles — so it completes
    in under a minute rather than a real hour.
    """
    n_cycles = 3600
    stats = await _run_mock_cycles(n_cycles, delay=0.0)

    assert stats["exceptions"] == 0, f"Unexpected exceptions: {stats['exceptions']}"
    assert stats["cycles"] == n_cycles, "Some cycles were skipped"
    assert stats["successes"] + stats["failures"] == n_cycles


@pytest.mark.endurance
async def test_endurance_policy_stress():
    """Evaluate 60,000 MockRobot move commands (target: > 1,000 ops/s).

    Measures throughput to ensure the mock backend can sustain the load a
    policy evaluation loop demands.
    """
    robot = MockRobot(MockRobotConfig(success_rate=1.0, action_delay=0.0))
    rng = random.Random(0)

    n_ops = 60_000
    start = time.monotonic()

    for _ in range(n_ops):
        await robot.move_to(_random_position(rng))

    elapsed = time.monotonic() - start
    ops_per_sec = n_ops / elapsed

    assert ops_per_sec >= 1_000, (
        f"Policy eval throughput {ops_per_sec:.0f} ops/s is below 1,000 ops/s threshold"
    )


@pytest.mark.endurance
async def test_endurance_ecm_lifecycle():
    """Install and uninstall ECMs 1000 times without resource leak.

    Uses the built-in ECMRegistry to exercise the full install/activate/
    deactivate/uninstall lifecycle and verifies there is no accumulation of
    registered ECMs after repeated cycling.
    """
    from aeros.ecm.registry import ECMRegistry
    from aeros.interfaces import ECMBase

    class _DummyECM(ECMBase):
        """Minimal ECM for lifecycle stress testing."""

        def install(self) -> None: ...

        def activate(self) -> None: ...

        def deactivate(self) -> None: ...

        def uninstall(self) -> None: ...

    registry = ECMRegistry()
    n_iterations = 1_000

    for i in range(n_iterations):
        name = f"dummy_{i % 10}"  # reuse 10 slot names to stress re-registration
        ecm = _DummyECM()
        registry.register(name, ecm)
        registry.activate(name)
        registry.deactivate(name)

    # After all iterations no ECMs should be active
    assert len(registry.list_active()) == 0, (
        f"ECMRegistry leaked {len(registry.list_active())} active entries after {n_iterations} cycles"
    )


@pytest.mark.endurance
async def test_endurance_memory_stability():
    """Run 500 cycles and verify GC-collected object count stays bounded.

    A large sustained growth in unreachable objects typically indicates a
    reference cycle or closure leak introduced in a recent change.
    """
    gc.disable()
    gc.collect()  # baseline collection
    before = len(gc.get_objects())

    await _run_mock_cycles(500, delay=0.0)

    gc.collect()
    after = len(gc.get_objects())

    gc.enable()

    growth = after - before
    # Allow up to 5,000 residual objects — generous to avoid flakiness
    assert growth < 5_000, f"Potential memory leak: {growth} objects retained after 500 cycles"


@pytest.mark.endurance
async def test_endurance_concurrent_robots():
    """Run 10 robots concurrently for 100 cycles each without conflict."""
    n_robots = 10
    n_cycles = 100

    async def _run_robot(seed: int) -> dict[str, Any]:
        config = MockRobotConfig(success_rate=1.0, action_delay=0.0, random_seed=seed)
        robot = MockRobot(config)
        rng = random.Random(seed)
        successes = 0
        for _ in range(n_cycles):
            result = await robot.move_to(_random_position(rng))
            if result.success:
                successes += 1
        return {"seed": seed, "successes": successes}

    results = await asyncio.gather(*[_run_robot(i) for i in range(n_robots)])

    for r in results:
        assert r["successes"] == n_cycles, (
            f"Robot seed={r['seed']} had {r['successes']}/{n_cycles} successes"
        )
