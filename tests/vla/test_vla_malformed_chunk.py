"""Malformed / empty action chunks must not be scored as a successful pick.

Regression: a ``{"done": true}`` chunk with no actions applied nothing and
clamped nothing, yet the loop returned status=success and the ECM mapped it
to ``success=True``. These tests pin the contract — missing/empty actions, a
missing ``server_pid``, and a non-finite payload each yield a malformed reason,
apply zero actions, and do NOT count as success — at the live-loaded skill and
at the ECM success mapping.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("yaml", reason="ECM loader needs pyyaml")
pytest.importorskip("requests", reason="VLA sidecar client needs requests")

from bridge.app.ecm.vla_pick import _result_is_success  # noqa: E402

from aeros.ecm.loader import ECMLoader  # noqa: E402
from aeros.vla.client import VLASidecarClient  # noqa: E402

_ECM_ROOT = Path(__file__).parent.parent.parent / "ecm_library"


def _load_skill_execute() -> Any:
    """Load the live vla_pick skill exactly as the bridge does."""
    loaded = ECMLoader(_ECM_ROOT).load("vla_pick")
    module = (loaded.get("skills") or {})["execute_vla_pick"]["module"]
    return module.execute


class _FakeRobot:
    """Minimal Robot stand-in: records how many actions reached apply()."""

    def __init__(self) -> None:
        self.apply_calls = 0

    async def observe(self, *, with_image: bool = False) -> dict[str, Any]:
        return {"proprio": {"ee_xyz": [0.0, 0.0, 0.0]}}

    async def apply(self, action: Any) -> dict[str, Any]:
        self.apply_calls += 1
        return {"ee_xyz": [0.0, 0.0, 0.0], "clamped": False, "violation": None}


_MALFORMED_CASES = [
    ("missing_actions", {"done": True, "server_pid": 4321, "backend": "stub"}),
    ("empty_actions", {"actions": [], "done": True, "server_pid": 4321, "backend": "stub"}),
    ("missing_server_pid", {"actions": [[0.1, 0.0, 0.0, 0.0, 0.0, 0.0]], "backend": "stub"}),
    ("malformed_action", {"actions": [[1.0, 2.0]], "server_pid": 4321, "backend": "stub"}),
    (
        "non_finite_action",
        {"actions": [[float("nan"), 0.0, 0.0]], "server_pid": 4321, "backend": "stub"},
    ),
]


@pytest.fixture()
def skill_execute() -> Any:
    return _load_skill_execute()


@pytest.mark.parametrize("reason,chunk", _MALFORMED_CASES, ids=[c[0] for c in _MALFORMED_CASES])
async def test_malformed_chunk_is_not_success(
    reason: str,
    chunk: dict[str, Any],
    skill_execute: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(VLASidecarClient, "infer", lambda self, obs: dict(chunk))

    robot = _FakeRobot()
    result = await skill_execute(
        robot,
        {"sidecar_url": "http://127.0.0.1:0", "goal_xyz": [0.0, 0.0, 0.0], "max_steps": 3},
    )

    assert result["status"] == "failed"
    assert result["reason"] == reason
    # Nothing was actuated — no clamp proof, so it cannot be a governed pick.
    assert result["apply_calls"] == 0
    assert robot.apply_calls == 0
    # The ECM success mapping independently rejects it.
    assert _result_is_success(result) is False


async def test_valid_chunk_applies_and_succeeds(
    skill_execute: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Control: a well-formed chunk applies its action and IS a success."""
    chunk = {
        "actions": [[0.1, 0.0, 0.0, 0.0, 0.0, 0.0]],
        "done": True,
        "server_pid": 4321,
        "backend": "stub",
    }
    monkeypatch.setattr(VLASidecarClient, "infer", lambda self, obs: dict(chunk))

    robot = _FakeRobot()
    result = await skill_execute(
        robot,
        {"sidecar_url": "http://127.0.0.1:0", "goal_xyz": [0.0, 0.0, 0.0], "max_steps": 3},
    )

    assert result["status"] == "success"
    assert "reason" not in result
    assert result["apply_calls"] == 1
    assert _result_is_success(result) is True


def test_result_is_success_requires_applied_actions() -> None:
    # A bare timeout that actuated nothing is NOT a success...
    assert _result_is_success({"status": "timeout", "apply_calls": 0}) is False
    # ...but a timeout that pushed clamped actions through the channel is.
    assert _result_is_success({"status": "timeout", "apply_calls": 5}) is True
    # An explicit malformed-response reason is never a success.
    assert (
        _result_is_success({"status": "success", "apply_calls": 5, "reason": "missing_actions"})
        is False
    )
