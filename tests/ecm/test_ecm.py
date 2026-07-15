"""Tests for ECM loader, registry, and lifecycle."""

from pathlib import Path

import pytest

from aeros.ecm.lifecycle import (
    ECMValidator,
    activate_ecm,
    deactivate_ecm,
    install_ecm,
    uninstall_ecm,
)
from aeros.ecm.loader import ECMLoader
from aeros.ecm.registry import ECMRegistry
from aeros.interfaces import ECMBase


class DummyECM(ECMBase):
    """Minimal ECM implementation for testing."""

    def __init__(self, ecm_id: str) -> None:
        self.ecm_id = ecm_id
        self._active = False
        self._install_called = False
        self._uninstall_called = False

    def install(self) -> None:
        self._install_called = True

    def activate(self) -> None:
        self._active = True

    def deactivate(self) -> None:
        self._active = False

    def uninstall(self) -> None:
        self._uninstall_called = True


# ---------------------------------------------------------------------------
# ECMValidator tests
# ---------------------------------------------------------------------------


def test_ecm_validator_valid_structure(tmp_path: Path) -> None:
    """ECMValidator passes a valid ECM directory."""
    (tmp_path / "ecm.yaml").write_text("name: test-ecm\nversion: 1.0.0\n")
    (tmp_path / "permissions.yaml").write_text("permissions: []\n")
    (tmp_path / "skills").mkdir()
    (tmp_path / "skills" / "skill.py").write_text("# skill\n")
    assert ECMValidator.validate(tmp_path) == []


def test_ecm_validator_missing_ecm_yaml(tmp_path: Path) -> None:
    (tmp_path / "permissions.yaml").write_text("permissions: []\n")
    (tmp_path / "skills").mkdir()
    errors = ECMValidator.validate(tmp_path)
    assert "Missing ecm.yaml" in errors


def test_ecm_validator_missing_permissions_yaml(tmp_path: Path) -> None:
    (tmp_path / "ecm.yaml").write_text("name: test-ecm\nversion: 1.0.0\n")
    (tmp_path / "skills").mkdir()
    errors = ECMValidator.validate(tmp_path)
    assert "Missing permissions.yaml" in errors


def test_ecm_validator_missing_skills_dir(tmp_path: Path) -> None:
    (tmp_path / "ecm.yaml").write_text("name: test-ecm\nversion: 1.0.0\n")
    (tmp_path / "permissions.yaml").write_text("permissions: []\n")
    errors = ECMValidator.validate(tmp_path)
    assert "Missing skills/ directory" in errors


# ---------------------------------------------------------------------------
# install_ecm / uninstall_ecm / lifecycle functions
# ---------------------------------------------------------------------------


def test_install_ecm_raises_on_invalid_structure(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="ECM validation failed"):
        install_ecm(tmp_path)


def test_install_ecm_succeeds_with_valid_structure(tmp_path: Path) -> None:
    (tmp_path / "ecm.yaml").write_text("name: test-ecm\nversion: 1.0.0\n")
    (tmp_path / "permissions.yaml").write_text("permissions: []\n")
    (tmp_path / "skills").mkdir()
    install_ecm(tmp_path)  # Should not raise


def test_activate_deactivate_uninstall_are_callable() -> None:
    activate_ecm("dummy-id")
    deactivate_ecm("dummy-id")
    uninstall_ecm("dummy-id")


# ---------------------------------------------------------------------------
# ECMRegistry tests
# ---------------------------------------------------------------------------


def test_ecm_registry_register_and_get() -> None:
    registry = ECMRegistry()
    ecm = DummyECM("ecm-1")
    registry.register("ecm-1", ecm)
    assert registry.get("ecm-1") is ecm


def test_ecm_registry_get_nonexistent_returns_none() -> None:
    registry = ECMRegistry()
    assert registry.get("nonexistent") is None


def test_ecm_registry_activate_and_deactivate() -> None:
    registry = ECMRegistry()
    ecm = DummyECM("ecm-1")
    registry.register("ecm-1", ecm)

    registry.activate("ecm-1")
    assert "ecm-1" in registry.list_active()
    assert ecm._active is True

    registry.deactivate("ecm-1")
    assert "ecm-1" not in registry.list_active()
    assert ecm._active is False


def test_ecm_registry_activate_unknown_raises_keyerror() -> None:
    registry = ECMRegistry()
    with pytest.raises(KeyError, match="unknown-ecm"):
        registry.activate("unknown-ecm")


def test_ecm_registry_deactivate_idempotent() -> None:
    registry = ECMRegistry()
    ecm = DummyECM("ecm-1")
    registry.register("ecm-1", ecm)
    registry.activate("ecm-1")
    registry.deactivate("ecm-1")
    registry.deactivate("ecm-1")  # Should not raise


def test_ecm_registry_multiple_ecms() -> None:
    registry = ECMRegistry()
    ecm1 = DummyECM("ecm-1")
    ecm2 = DummyECM("ecm-2")
    registry.register("ecm-1", ecm1)
    registry.register("ecm-2", ecm2)
    registry.activate("ecm-1")
    registry.activate("ecm-2")
    assert set(registry.list_active()) == {"ecm-1", "ecm-2"}

    registry.deactivate("ecm-1")
    assert registry.list_active() == ["ecm-2"]


# ---------------------------------------------------------------------------
# ECMLoader tests
# ---------------------------------------------------------------------------


def test_ecm_loader_loads_valid_ecm(tmp_path: Path) -> None:
    ecm_dir = tmp_path / "my-ecm"
    ecm_dir.mkdir()
    (ecm_dir / "ecm.yaml").write_text("name: my-ecm\nversion: 1.0.0\ndescription: test\n")
    (ecm_dir / "permissions.yaml").write_text("permissions: []\n")
    (ecm_dir / "skills").mkdir()

    loader = ECMLoader(tmp_path)
    result = loader.load("my-ecm")
    assert result["name"] == "my-ecm"
    assert result["metadata"]["name"] == "my-ecm"


def test_ecm_loader_load_missing_yaml_raises(tmp_path: Path) -> None:
    ecm_dir = tmp_path / "broken-ecm"
    ecm_dir.mkdir()
    (ecm_dir / "permissions.yaml").write_text("permissions: []\n")
    (ecm_dir / "skills").mkdir()

    loader = ECMLoader(tmp_path)
    with pytest.raises(FileNotFoundError, match="ecm.yaml not found"):
        loader.load("broken-ecm")


def test_ecm_loader_load_nonexistent_raises(tmp_path: Path) -> None:
    loader = ECMLoader(tmp_path)
    with pytest.raises(FileNotFoundError):
        loader.load("does-not-exist")


def test_ecm_loader_list_ecms(tmp_path: Path) -> None:
    for name in ("ecm-a", "ecm-b"):
        d = tmp_path / name
        d.mkdir()
        (d / "ecm.yaml").write_text(f"name: {name}\nversion: 1.0\n")
        (d / "permissions.yaml").write_text("permissions: []\n")
        (d / "skills").mkdir()

    (tmp_path / "not-an-ecm").mkdir()

    loader = ECMLoader(tmp_path)
    assert set(loader.list_ecms()) == {"ecm-a", "ecm-b"}


def test_ecm_loader_loads_skills_directory(tmp_path: Path) -> None:
    ecm_dir = tmp_path / "skill-ecm"
    ecm_dir.mkdir()
    (ecm_dir / "ecm.yaml").write_text("name: skill-ecm\nversion: 1.0\n")
    (ecm_dir / "permissions.yaml").write_text("permissions: []\n")
    skills_dir = ecm_dir / "skills"
    skills_dir.mkdir()
    (skills_dir / "foo.py").write_text("# foo skill\n")
    (skills_dir / "_private.py").write_text("# private\n")
    (skills_dir / "bar.py").write_text("# bar skill\n")

    loader = ECMLoader(tmp_path)
    result = loader.load("skill-ecm")
    assert "foo" in result["skills"]
    assert "bar" in result["skills"]
    assert "_private" not in result["skills"]


def test_ecm_loader_caches_in_registry(tmp_path: Path) -> None:
    ecm_dir = tmp_path / "cached-ecm"
    ecm_dir.mkdir()
    (ecm_dir / "ecm.yaml").write_text("name: cached-ecm\nversion: 1.0\n")
    (ecm_dir / "permissions.yaml").write_text("permissions: []\n")
    (ecm_dir / "skills").mkdir()

    loader = ECMLoader(tmp_path)
    loader.load("cached-ecm")
    assert "cached-ecm" in loader._registry


# ---------------------------------------------------------------------------
# Dynamic skill module loading tests
# ---------------------------------------------------------------------------


def test_ecm_loader_skill_module_is_loaded(tmp_path: Path) -> None:
    """Skills should be loaded as real modules, not None."""
    ecm_dir = tmp_path / "mod-ecm"
    ecm_dir.mkdir()
    (ecm_dir / "ecm.yaml").write_text("name: mod-ecm\nversion: 1.0\n")
    (ecm_dir / "permissions.yaml").write_text("permissions: []\n")
    skills_dir = ecm_dir / "skills"
    skills_dir.mkdir()
    (skills_dir / "greet.py").write_text("def run():\n    return 'hello'\n")

    loader = ECMLoader(tmp_path)
    result = loader.load("mod-ecm")
    skill_entry = result["skills"]["greet"]
    assert skill_entry is not None
    assert "module" in skill_entry
    assert skill_entry["ecm_id"] == "mod-ecm"


def test_ecm_loader_skill_module_is_callable(tmp_path: Path) -> None:
    """Loaded skill module should expose callable run() function."""
    ecm_dir = tmp_path / "callable-ecm"
    ecm_dir.mkdir()
    (ecm_dir / "ecm.yaml").write_text("name: callable-ecm\nversion: 1.0\n")
    (ecm_dir / "permissions.yaml").write_text("permissions: []\n")
    skills_dir = ecm_dir / "skills"
    skills_dir.mkdir()
    (skills_dir / "action.py").write_text("def run():\n    return 42\n")

    loader = ECMLoader(tmp_path)
    result = loader.load("callable-ecm")
    module = result["skills"]["action"]["module"]
    assert callable(module.run)
    assert module.run() == 42


def test_ecm_loader_bad_skill_does_not_crash(tmp_path: Path) -> None:
    """A skill with a syntax error should log a warning but not crash loading."""
    ecm_dir = tmp_path / "bad-skill-ecm"
    ecm_dir.mkdir()
    (ecm_dir / "ecm.yaml").write_text("name: bad-skill-ecm\nversion: 1.0\n")
    (ecm_dir / "permissions.yaml").write_text("permissions: []\n")
    skills_dir = ecm_dir / "skills"
    skills_dir.mkdir()
    (skills_dir / "good.py").write_text("def run():\n    return 'ok'\n")
    (skills_dir / "bad.py").write_text("def run(\n    # syntax error\n")

    loader = ECMLoader(tmp_path)
    result = loader.load("bad-skill-ecm")
    # good skill should load fine
    assert result["skills"]["good"] is not None
    # bad skill should be None (not crash)
    assert result["skills"]["bad"] is None


def test_ecm_loader_skill_ecm_id_matches_ecm_name(tmp_path: Path) -> None:
    """Each loaded skill should carry the ecm_id of its parent ECM."""
    ecm_dir = tmp_path / "id-ecm"
    ecm_dir.mkdir()
    (ecm_dir / "ecm.yaml").write_text("name: id-ecm\nversion: 1.0\n")
    (ecm_dir / "permissions.yaml").write_text("permissions: []\n")
    skills_dir = ecm_dir / "skills"
    skills_dir.mkdir()
    (skills_dir / "task.py").write_text("def execute():\n    pass\n")

    loader = ECMLoader(tmp_path)
    result = loader.load("id-ecm")
    assert result["skills"]["task"]["ecm_id"] == "id-ecm"
