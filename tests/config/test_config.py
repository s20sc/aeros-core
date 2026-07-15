"""Tests for config module."""

from aeros.config import load_settings


def test_load_settings_defaults(monkeypatch):
    """load_settings returns defaults when env vars are not set."""
    monkeypatch.delenv("AEROS_ROBOT_TYPE", raising=False)
    monkeypatch.delenv("AEROS_ECM_ROOT", raising=False)
    monkeypatch.delenv("AEROS_MAX_TURNS", raising=False)
    monkeypatch.delenv("AEROS_ACTION_TIMEOUT", raising=False)

    settings = load_settings()
    assert settings["robot_type"] == "mock"
    assert settings["ecm_root"] == "./ecm_library"
    assert settings["max_turns"] == 20
    assert settings["action_timeout_sec"] == 30.0


def test_load_settings_from_env(monkeypatch):
    """load_settings reads values from environment variables."""
    monkeypatch.setenv("AEROS_ROBOT_TYPE", "ros2")
    monkeypatch.setenv("AEROS_ECM_ROOT", "/custom/ecm/path")
    monkeypatch.setenv("AEROS_MAX_TURNS", "50")
    monkeypatch.setenv("AEROS_ACTION_TIMEOUT", "15.5")

    settings = load_settings()
    assert settings["robot_type"] == "ros2"
    assert settings["ecm_root"] == "/custom/ecm/path"
    assert settings["max_turns"] == 50
    assert settings["action_timeout_sec"] == 15.5
