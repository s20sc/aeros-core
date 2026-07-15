"""Tests for stochastic perception functions."""

from __future__ import annotations

import random

from aeros.runtime.perception import (
    detect_grasp_alignment,
    detect_workspace_ready,
    detect_wrapper_alignment,
)


def test_wrapper_alignment_deterministic_success() -> None:
    """With seed that yields > 0.7, alignment succeeds."""
    rng = random.Random(42)
    # Run enough times to see both outcomes
    results = [detect_wrapper_alignment(rng) for _ in range(100)]
    assert any(results)  # at least one success
    assert not all(results)  # at least one failure (~30% fail rate)


def test_wrapper_alignment_success_rate() -> None:
    """Success rate should be approximately 70%."""
    rng = random.Random(0)
    results = [detect_wrapper_alignment(rng) for _ in range(1000)]
    rate = sum(results) / len(results)
    assert 0.6 < rate < 0.8


def test_workspace_ready_both_present() -> None:
    assert detect_workspace_ready(dough_on_workspace=True, filling_on_workspace=True) is True


def test_workspace_ready_missing_dough() -> None:
    assert detect_workspace_ready(dough_on_workspace=False, filling_on_workspace=True) is False


def test_workspace_ready_missing_filling() -> None:
    assert detect_workspace_ready(dough_on_workspace=True, filling_on_workspace=False) is False


def test_grasp_alignment_success_rate() -> None:
    """Success rate should be approximately 65%."""
    rng = random.Random(0)
    results = [detect_grasp_alignment(rng) for _ in range(1000)]
    rate = sum(results) / len(results)
    assert 0.55 < rate < 0.75
