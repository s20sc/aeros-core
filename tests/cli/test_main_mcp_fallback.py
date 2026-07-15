"""``aeros --help`` must keep working when the ``[mcp]`` extra is not installed."""

from __future__ import annotations

import sys

import pytest


def test_help_succeeds_when_mcp_extra_missing(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "aeros.cli.mcp", None)
    monkeypatch.setattr(sys, "argv", ["aeros", "--help"])

    from aeros.cli import main as cli_main

    with pytest.raises(SystemExit) as exc_info:
        cli_main.main()
    assert exc_info.value.code == 0

    out = capsys.readouterr().out
    assert "MCP server (requires: pip install aeros[mcp])" in out


def test_mcp_stub_prints_install_hint(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "aeros.cli.mcp", None)
    monkeypatch.setattr(sys, "argv", ["aeros", "mcp", "serve"])

    from aeros.cli import main as cli_main

    with pytest.raises(SystemExit) as exc_info:
        cli_main.main()
    assert exc_info.value.code == 2

    err = capsys.readouterr().err
    assert "pip install 'aeros[mcp]'" in err
