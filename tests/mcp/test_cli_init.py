"""Day-8 regression tests for ``aeros init``."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from aeros.cli.init import _cmd_init


class _Args:
    def __init__(self, **kwargs: object) -> None:
        kwargs.setdefault("minimal", False)
        for k, v in kwargs.items():
            setattr(self, k, v)


def test_init_creates_workspace_and_prints_hint(tmp_path: Path, capsys) -> None:
    workspace = tmp_path / "aeros-home"
    with patch("aeros.cli.init._probe_bridge", return_value=(None, "connection refused")):
        rc = _cmd_init(
            _Args(
                workspace=str(workspace),
                bridge_url="http://127.0.0.1:65500",
            )
        )
    assert rc == 0
    out = capsys.readouterr().out
    # Workspace + keys dir exist.
    assert workspace.is_dir()
    assert (workspace / "keys").is_dir()
    # First-run banner names the workspace.
    assert "workspace created at" in out
    # Hint banner present even when bridge is unreachable.
    assert "aeros mcp serve" in out
    assert "aeros mcp ping" in out
    assert "aeros mcp tools list" in out
    assert "NOT reachable" in out
    # The actionable error reason is shown — no raw stack trace.
    assert "connection refused" in out
    assert "Traceback" not in out


def test_init_reports_bridge_when_reachable(tmp_path: Path, capsys) -> None:
    payload = {"identity_hash": "abc123", "backend": "MockRobot"}
    with patch("aeros.cli.init._probe_bridge", return_value=(payload, None)):
        rc = _cmd_init(
            _Args(
                workspace=str(tmp_path / "ws"),
                bridge_url="http://bridge",
            )
        )
    assert rc == 0
    out = capsys.readouterr().out
    assert "abc123" in out
    assert "MockRobot" in out
    assert "aeros mcp serve" in out


def test_init_is_idempotent_and_reports_existing_workspace(tmp_path: Path, capsys) -> None:
    workspace = tmp_path / "aeros-home"
    with patch("aeros.cli.init._probe_bridge", return_value=(None, "timeout")):
        rc1 = _cmd_init(_Args(workspace=str(workspace), bridge_url="http://x"))
        out1 = capsys.readouterr().out
        rc2 = _cmd_init(_Args(workspace=str(workspace), bridge_url="http://x"))
        out2 = capsys.readouterr().out
    assert rc1 == 0
    assert rc2 == 0
    assert "workspace created at" in out1
    assert "already initialised" in out2
    assert (workspace / "keys").is_dir()


def test_init_minimal_skips_scaffold(tmp_path: Path, capsys) -> None:
    workspace = tmp_path / "would-not-exist"
    with patch("aeros.cli.init._probe_bridge", return_value=(None, "connection refused")):
        rc = _cmd_init(
            _Args(
                workspace=str(workspace),
                bridge_url="http://127.0.0.1:65500",
                minimal=True,
            )
        )
    assert rc == 0
    out = capsys.readouterr().out
    # --minimal must not scaffold anything.
    assert not workspace.exists()
    assert "skipping workspace scaffold" in out
    # Next-step hints still surface so the user can act on them.
    assert "aeros mcp serve" in out
