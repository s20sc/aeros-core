"""SmolVLA sidecar startup smoke (DoD Stage1-T1 #4).

Proves SmolVLA (LeRobot, Apache-2.0) loads in the out-of-process sidecar and
returns an action chunk for one Franka-shaped observation. Manipulation
success is NOT graded — only that the policy runs and its action stream feeds
the governed loop.

This is an *environment* skip, not a masking xfail: SmolVLA needs torch +
lerobot + downloadable weights (and ideally a GPU). When those are absent the
test skips, exactly like the libseccomp gate on the seccomp tests. When the
deps ARE present it runs for real and asserts a non-empty action chunk.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

pytest.importorskip("torch", reason="SmolVLA backend needs torch (aeros[vla])")
pytest.importorskip("lerobot", reason="SmolVLA backend needs lerobot (aeros[vla], Apache-2.0)")

from aeros.vla.backends import (  # noqa: E402
    _SMOLVLA_MAX_EE_SPEED_MS,
    SmolVLAUnavailable,
    make_backend,
)
from aeros.vla.client import VLASidecarClient, encode_observation  # noqa: E402
from aeros.vla.sidecar import launch_sidecar  # noqa: E402


def _franka_observation() -> dict:
    rgb = np.zeros((256, 256, 3), dtype=np.uint8)
    return {
        "proprio": {
            "ee_xyz": [0.4, 0.0, 0.45],
            "joint_positions": [0.0, -0.3, 0.0, -2.2, 0.0, 2.0, 0.8],
            "gripper_width": 0.08,
        },
        "rgb": rgb,
        "goal_xyz": [0.5, 0.1, 0.4],
        "task": "pick the cube",
        "step": 0,
    }


def test_smolvla_backend_loads_and_infers_in_process() -> None:
    try:
        backend = make_backend("smolvla")
    except SmolVLAUnavailable as exc:
        pytest.skip(f"SmolVLA weights/GPU unavailable: {exc}")

    chunk = backend.infer(encode_observation(_franka_observation()))
    assert chunk["backend"] == "smolvla"
    assert isinstance(chunk["actions"], list) and len(chunk["actions"]) >= 1
    # The action-space adaptation boundary guarantees the converted command is
    # finite, bounded, and the right width — not the raw policy vector.
    action = chunk["actions"][0]
    assert len(action) >= 3
    assert all(math.isfinite(x) for x in action)
    assert all(abs(x) <= _SMOLVLA_MAX_EE_SPEED_MS + 1e-9 for x in action[:3])


def test_smolvla_sidecar_serves_action_chunk_out_of_process() -> None:
    # Probe availability in-process first so we skip cleanly instead of
    # launching a child that crashes on a missing-weights import.
    try:
        make_backend("smolvla")
    except SmolVLAUnavailable as exc:
        pytest.skip(f"SmolVLA weights/GPU unavailable: {exc}")

    with launch_sidecar("smolvla", startup_timeout_s=120.0) as sc:
        client = VLASidecarClient(sc.base_url, timeout_s=120.0)
        assert client.health()["backend"] == "smolvla"
        chunk = client.infer(_franka_observation())
        assert chunk["backend"] == "smolvla"
        assert len(chunk["actions"]) >= 1
        assert chunk["server_pid"] == sc.pid
