"""Sidecar + stub-backend contract, no simulator required.

Covers the out-of-process inference boundary and the deterministic stub policy
independently of MuJoCo so the architecture's swap/sidecar seam is gated in
plain CI too.
"""

from __future__ import annotations

import math
import os

import pytest

pytest.importorskip("fastapi", reason="aeros[bridge] not installed")
pytest.importorskip("uvicorn", reason="aeros[bridge] not installed")

from aeros.vla.backends import (  # noqa: E402
    _SMOLVLA_ACTION_DIM,
    _SMOLVLA_MAX_EE_SPEED_MS,
    StubVLABackend,
    adapt_smolvla_action,
    make_backend,
)
from aeros.vla.client import VLASidecarClient, decode_rgb, encode_observation  # noqa: E402
from aeros.vla.sidecar import launch_sidecar  # noqa: E402


def test_stub_backend_emits_over_envelope_action_toward_goal() -> None:
    backend = StubVLABackend()
    obs = {"proprio": {"ee_xyz": [0.0, 0.0, 0.0]}, "goal_xyz": [1.0, 0.0, 0.0]}
    chunk = backend.infer(obs)
    assert chunk["backend"] == "stub"
    speed = math.dist(chunk["actions"][0][:3], [0.0, 0.0, 0.0])
    assert speed > 2.0, "stub must emit an over-envelope command so the clamp is load-bearing"
    # Direction tracks the goal (feedback): +x goal -> +x velocity.
    assert chunk["actions"][0][0] > 0


def test_stub_backend_reports_done_at_goal() -> None:
    backend = StubVLABackend()
    chunk = backend.infer({"proprio": {"ee_xyz": [0.5, 0.5, 0.5]}, "goal_xyz": [0.5, 0.5, 0.5]})
    assert chunk["done"] is True


# --------------- SmolVLA action-space adaptation (no torch) --------------- #


def test_adapt_smolvla_action_denormalizes_and_bounds() -> None:
    """The adaptation boundary maps a raw policy vector into the Franka
    action-space contract: finite, bounded EE velocity, right dimensionality.

    Regression: the SmolVLA backend previously fed the raw ``select_action()``
    vector through as m/s with no unit/dim check.
    """
    # An over-range, 7-wide normalized vector (SmolVLA emits ~[-1,1]).
    cmd = adapt_smolvla_action([5.0, -3.0, 0.5, 2.0, -2.0, 0.0, 9.9])
    assert len(cmd) == _SMOLVLA_ACTION_DIM
    assert all(math.isfinite(v) for v in cmd)
    # Linear components are denormalized + clipped into the m/s envelope.
    assert all(abs(v) <= _SMOLVLA_MAX_EE_SPEED_MS + 1e-9 for v in cmd[:3])
    assert cmd[0] == pytest.approx(_SMOLVLA_MAX_EE_SPEED_MS)  # +5 clipped to +1 * scale
    assert cmd[1] == pytest.approx(-_SMOLVLA_MAX_EE_SPEED_MS)  # -3 clipped to -1 * scale
    # Angular components are bounded too (reserved/ignored by the 4a sim).
    assert all(abs(v) <= 1.0 + 1e-9 for v in cmd[3:])


def test_adapt_smolvla_action_pads_short_vector() -> None:
    cmd = adapt_smolvla_action([0.2, -0.1, 0.3])
    assert len(cmd) == _SMOLVLA_ACTION_DIM
    assert cmd[3:] == [0.0, 0.0, 0.0]


@pytest.mark.parametrize("bad", [[float("nan"), 0.0, 0.0], [0.0, float("inf"), 0.0]])
def test_adapt_smolvla_action_rejects_non_finite(bad: list[float]) -> None:
    with pytest.raises(ValueError, match="non-finite"):
        adapt_smolvla_action(bad)


def test_adapt_smolvla_action_rejects_too_short() -> None:
    with pytest.raises(ValueError, match=">=3"):
        adapt_smolvla_action([1.0, 2.0])


def test_make_backend_rejects_unknown() -> None:
    with pytest.raises(ValueError, match="unknown VLA backend"):
        make_backend("definitely-not-a-backend")


def test_rgb_survives_the_wire_roundtrip() -> None:
    np = pytest.importorskip("numpy")
    rgb = (np.arange(2 * 3 * 3, dtype=np.uint8)).reshape(2, 3, 3)
    decoded = decode_rgb(encode_observation({"rgb": rgb}))
    assert np.array_equal(decoded, rgb)


def test_sidecar_inference_runs_out_of_process() -> None:
    with launch_sidecar("stub") as sc:
        assert sc.pid != os.getpid()
        client = VLASidecarClient(sc.base_url)
        assert client.health() == {"status": "ok", "backend": "stub", "pid": sc.pid}
        chunk = client.infer(
            {"proprio": {"ee_xyz": [0.0, 0.0, 0.0]}, "goal_xyz": [0.0, 0.0, 1.0], "step": 0},
        )
        # The action came back from the sidecar's pid, not ours — inference is
        # genuinely out of the caller's process.
        assert chunk["server_pid"] == sc.pid
        assert chunk["server_pid"] != os.getpid()
        assert len(chunk["actions"]) >= 1
