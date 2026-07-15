"""Concurrency stress test for PolicyEngine.

Verifies that 1000 concurrent check_permission calls produce correct,
consistent results with no data races on the _blocked_skills set.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pytest

from aeros.governance import PolicyEngine, SystemPolicy

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

CONCURRENCY = 1000
THREADS = 32

ECM_ID = "ecm-concurrency"
# Omit allowed_skills so Layer 2 passes through — we want to test
# Layer 1 (operator block) in isolation.
BASE_PERMISSIONS: dict = {
    "risk_level": "low",
    "actuators": ["arm", "gripper"],
}

# ---------------------------------------------------------------------------
# Test: concurrent read-only checks
# ---------------------------------------------------------------------------


def test_concurrent_read_only() -> None:
    """1000 concurrent check_permission calls on an unmodified engine should all ALLOW."""
    engine = PolicyEngine()
    results: list[bool] = []
    lock = threading.Lock()

    def worker(skill_name: str) -> bool:
        r = engine.check_permission(skill_name, ECM_ID, BASE_PERMISSIONS)
        with lock:
            results.append(r.allowed)
        return r.allowed

    with ThreadPoolExecutor(max_workers=THREADS) as pool:
        futures = [pool.submit(worker, f"skill_{chr(97 + i % 3)}") for i in range(CONCURRENCY)]
        for f in as_completed(futures):
            assert f.result() is True, "Expected ALLOW for all read-only checks"

    assert len(results) == CONCURRENCY
    assert all(results), f"Expected all {CONCURRENCY} checks to pass, got {sum(results)}"


# ---------------------------------------------------------------------------
# Test: concurrent read + write (block/unblock)
# ---------------------------------------------------------------------------


def test_concurrent_read_write() -> None:
    """Interleaved block/unblock + check_permission must not crash or corrupt state."""
    engine = PolicyEngine()
    errors: list[str] = []
    lock = threading.Lock()

    def checker(skill_name: str, iterations: int) -> None:
        for _ in range(iterations):
            try:
                _r = engine.check_permission(skill_name, ECM_ID, BASE_PERMISSIONS)
                # result can be True or False depending on block timing
            except Exception as exc:
                with lock:
                    errors.append(f"check_permission raised: {exc}")

    def blocker(skill_name: str, iterations: int) -> None:
        for _ in range(iterations):
            try:
                engine.block_skill(skill_name)
                engine.unblock_skill(skill_name)
            except Exception as exc:
                with lock:
                    errors.append(f"block/unblock raised: {exc}")

    iterations = CONCURRENCY // 4
    with ThreadPoolExecutor(max_workers=THREADS) as pool:
        futures = []
        for _ in range(16):
            futures.append(pool.submit(checker, "skill_a", iterations))
            futures.append(pool.submit(blocker, "skill_a", iterations))
        for f in as_completed(futures):
            f.result()

    assert not errors, f"Got {len(errors)} errors during concurrent read/write: {errors[:5]}"


# ---------------------------------------------------------------------------
# Test: concurrent block across different skills
# ---------------------------------------------------------------------------


def test_concurrent_block_different_skills() -> None:
    """Blocking different skills from different threads should be isolated."""
    engine = PolicyEngine()
    skills = [f"skill_{i}" for i in range(50)]
    errors: list[str] = []
    lock = threading.Lock()

    def block_and_check(skill: str) -> None:
        engine.block_skill(skill)
        r = engine.check_permission(skill, ECM_ID, BASE_PERMISSIONS)
        if r.allowed is not False:
            with lock:
                errors.append(f"{skill} should be blocked but got allowed={r.allowed}")
        engine.unblock_skill(skill)
        r2 = engine.check_permission(skill, ECM_ID, BASE_PERMISSIONS)
        if r2.allowed is not True:
            with lock:
                errors.append(f"{skill} should be unblocked but got allowed={r2.allowed}")

    with ThreadPoolExecutor(max_workers=THREADS) as pool:
        futures = [pool.submit(block_and_check, s) for s in skills]
        for f in as_completed(futures):
            f.result()

    assert not errors, f"Got {len(errors)} isolation errors: {errors[:5]}"


# ---------------------------------------------------------------------------
# Test: throughput benchmark
# ---------------------------------------------------------------------------


def test_throughput_benchmark() -> None:
    """Measure check_permission throughput; log result for manual review."""
    engine = PolicyEngine()
    n = 10_000
    start = time.perf_counter()
    for _ in range(n):
        engine.check_permission("skill_a", ECM_ID, BASE_PERMISSIONS)
    elapsed = time.perf_counter() - start
    rate = n / elapsed
    print(f"\nPolicyEngine throughput: {rate:.0f} checks/sec ({elapsed * 1e6 / n:.1f} μs/check)")
    assert rate > 10_000, f"Throughput too low: {rate:.0f} checks/sec"
