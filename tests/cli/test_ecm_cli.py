"""Tests for the `aeros ecm` CLI (phase G)."""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import pytest

from aeros.cli.ecm import (
    ECM_PACKAGE_EXT,
    cmd_inspect,
    cmd_install,
    cmd_key_generate,
    cmd_key_list,
    cmd_list,
    cmd_package,
    cmd_sign,
    cmd_uninstall,
    cmd_verify,
    register_ecm_commands,
)

# -------- shared helpers --------


def _make_source(dirpath: Path, capability: str = "manipulation.fold_and_pinch") -> Path:
    """Build a minimal ECM source directory: manifest.json + ecm.py."""
    src = dirpath / "my_ecm"
    src.mkdir()
    manifest = {
        "capability": capability,
        "ecm_name": "DumplingECM",
        "contract_version": "1.0.0",
        "description": "Fold and pinch a dumpling skin",
        "preconditions": {"filling_on_skin": True},
        "postconditions": {"dumpling_sealed": True},
        "required_sensors": ["wrist_camera"],
        "required_actuators": ["arm", "gripper"],
        "risk_profile": {"default_risk_level": "medium"},
        "timeout_seconds": 15,
        "recovery_actions": ["release_skin"],
    }
    (src / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (src / "ecm.py").write_text("# implementation goes here\n", encoding="utf-8")
    return src


def _ns(**kwargs) -> argparse.Namespace:
    return argparse.Namespace(**kwargs)


# -------- package --------


def test_package_creates_aecm_file(tmp_path: Path) -> None:
    src = _make_source(tmp_path)
    rc = cmd_package(_ns(source=str(src), output_dir=str(tmp_path)))
    assert rc == 0
    archives = list(tmp_path.glob(f"*{ECM_PACKAGE_EXT}"))
    assert len(archives) == 1
    archive = archives[0]
    assert "manipulation_fold_and_pinch" in archive.name
    assert "1.0.0" in archive.name


def test_package_archive_contains_manifest_and_implementation(tmp_path: Path) -> None:
    src = _make_source(tmp_path)
    cmd_package(_ns(source=str(src), output_dir=str(tmp_path)))
    archive = next(tmp_path.glob(f"*{ECM_PACKAGE_EXT}"))
    with zipfile.ZipFile(archive) as zf:
        names = zf.namelist()
    assert "manifest.json" in names
    assert "ecm.py" in names


def test_package_rejects_missing_manifest(tmp_path: Path) -> None:
    src = tmp_path / "broken"
    src.mkdir()
    (src / "ecm.py").write_text("", encoding="utf-8")
    rc = cmd_package(_ns(source=str(src), output_dir=str(tmp_path)))
    assert rc == 2


def test_package_rejects_manifest_missing_required_field(tmp_path: Path) -> None:
    src = tmp_path / "missing_field"
    src.mkdir()
    (src / "manifest.json").write_text(
        json.dumps({"capability": "x.y"}),  # missing ecm_name + contract_version
        encoding="utf-8",
    )
    rc = cmd_package(_ns(source=str(src), output_dir=str(tmp_path)))
    assert rc == 2


def test_package_rejects_non_directory_source(tmp_path: Path) -> None:
    rc = cmd_package(_ns(source=str(tmp_path / "does_not_exist"), output_dir=str(tmp_path)))
    assert rc == 2


# -------- install --------


def test_install_extracts_into_target_dirs(tmp_path: Path) -> None:
    src = _make_source(tmp_path)
    cmd_package(_ns(source=str(src), output_dir=str(tmp_path)))
    archive = next(tmp_path.glob(f"*{ECM_PACKAGE_EXT}"))

    contracts_dir = tmp_path / "contracts"
    py_dir = tmp_path / "ecm_py"
    rc = cmd_install(
        _ns(
            package=str(archive),
            contracts_dir=str(contracts_dir),
            ecm_py_dir=str(py_dir),
        ),
    )
    assert rc == 0

    # Contract JSON written under slug
    contract_files = list(contracts_dir.glob("*.json"))
    assert len(contract_files) == 1
    contract_data = json.loads(contract_files[0].read_text(encoding="utf-8"))
    assert contract_data["capability"] == "manipulation.fold_and_pinch"

    # Python file extracted under slug-named dir
    extracted = list(py_dir.glob("manipulation_fold_and_pinch/*"))
    assert any(p.name == "ecm.py" for p in extracted)


def test_install_generated_init_exports_manifest_ecm_name(tmp_path: Path) -> None:
    src = _make_source(tmp_path)
    (src / "ecm.py").write_text(
        "class DumplingECM:\n    pass\n",
        encoding="utf-8",
    )
    cmd_package(_ns(source=str(src), output_dir=str(tmp_path)))
    archive = next(tmp_path.glob(f"*{ECM_PACKAGE_EXT}"))

    py_dir = tmp_path / "ecm_py"
    rc = cmd_install(
        _ns(
            package=str(archive),
            contracts_dir=str(tmp_path / "contracts"),
            ecm_py_dir=str(py_dir),
        ),
    )

    assert rc == 0
    init_text = (py_dir / "manipulation_fold_and_pinch" / "__init__.py").read_text(
        encoding="utf-8",
    )
    assert "from .ecm import DumplingECM" in init_text
    assert '__all__ = ["DumplingECM"]' in init_text


def test_install_rejects_missing_package(tmp_path: Path) -> None:
    rc = cmd_install(
        _ns(
            package=str(tmp_path / "nope.aecm"),
            contracts_dir=str(tmp_path),
            ecm_py_dir=str(tmp_path),
        ),
    )
    assert rc == 2


def test_install_rejects_archive_without_manifest(tmp_path: Path) -> None:
    archive = tmp_path / "bad.aecm"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("ecm.py", "# no manifest")
    rc = cmd_install(
        _ns(
            package=str(archive),
            contracts_dir=str(tmp_path / "out"),
            ecm_py_dir=str(tmp_path / "py"),
        ),
    )
    assert rc == 2


# -------- uninstall --------


def test_uninstall_removes_contract_and_python_dir(tmp_path: Path) -> None:
    contracts_dir = tmp_path / "contracts"
    py_dir = tmp_path / "ecm_py"
    contracts_dir.mkdir()
    target = py_dir / "manipulation_fold_and_pinch"
    target.mkdir(parents=True)
    (contracts_dir / "manipulation_fold_and_pinch.json").write_text(
        json.dumps({"capability": "manipulation.fold_and_pinch"}),
        encoding="utf-8",
    )
    (target / "ecm.py").write_text("# implementation\n", encoding="utf-8")

    rc = cmd_uninstall(
        _ns(
            capability="manipulation.fold_and_pinch",
            contracts_dir=str(contracts_dir),
            ecm_py_dir=str(py_dir),
            bridge_main=str(tmp_path / "main.py"),
        ),
    )

    assert rc == 0
    assert not (contracts_dir / "manipulation_fold_and_pinch.json").exists()
    assert not target.exists()


def test_uninstall_warns_and_prints_main_py_diff_when_still_registered(
    tmp_path: Path,
    capsys,
) -> None:
    contracts_dir = tmp_path / "contracts"
    py_dir = tmp_path / "ecm_py"
    contracts_dir.mkdir()
    (py_dir / "manipulation_fold_and_pinch").mkdir(parents=True)
    (contracts_dir / "manipulation_fold_and_pinch.json").write_text("{}", encoding="utf-8")
    main_py = tmp_path / "main.py"
    main_py.write_text(
        "\n".join(
            [
                "from bridge.app.ecm.grasp_and_place import GraspAndPlaceECM",
                "from bridge.app.ecm.manipulation_fold_and_pinch import DumplingECM",
                "",
                "_REGISTERED_CAPABILITIES = [",
                '    "manipulation.grasp",',
                '    "manipulation.fold_and_pinch",',
                "]",
                "",
                "def _build_ecm_registry(robot):",
                "    registry = {}",
                "    dumpling = DumplingECM(robot=robot)",
                "    for cap in dumpling.capabilities:",
                "        registry[cap] = dumpling",
                "    return registry",
            ],
        )
        + "\n",
        encoding="utf-8",
    )

    rc = cmd_uninstall(
        _ns(
            capability="manipulation.fold_and_pinch",
            contracts_dir=str(contracts_dir),
            ecm_py_dir=str(py_dir),
            bridge_main=str(main_py),
        ),
    )

    captured = capsys.readouterr()
    assert rc == 0
    assert "still appears" in captured.err
    assert "--- bridge/app/main.py" in captured.out
    assert "-from bridge.app.ecm.manipulation_fold_and_pinch import DumplingECM" in captured.out
    assert '-    "manipulation.fold_and_pinch",' in captured.out
    assert "-    dumpling = DumplingECM(robot=robot)" in captured.out
    assert "-    for cap in dumpling.capabilities:" in captured.out
    assert "-        registry[cap] = dumpling" in captured.out


def test_uninstall_is_idempotent_when_files_are_already_absent(
    tmp_path: Path,
    capsys,
) -> None:
    rc = cmd_uninstall(
        _ns(
            capability="manipulation.fold_and_pinch",
            contracts_dir=str(tmp_path / "contracts"),
            ecm_py_dir=str(tmp_path / "ecm_py"),
            bridge_main=str(tmp_path / "main.py"),
        ),
    )

    captured = capsys.readouterr()
    assert rc == 0
    assert "already absent" in captured.out


# -------- list --------


def test_list_reads_shipped_contracts(tmp_path: Path, capsys) -> None:
    contracts_dir = tmp_path / "contracts"
    contracts_dir.mkdir()
    (contracts_dir / "a.json").write_text(
        json.dumps({"capability": "x.first", "ecm_name": "Alpha", "contract_version": "1.0.0"}),
        encoding="utf-8",
    )
    (contracts_dir / "b.json").write_text(
        json.dumps({"capability": "x.second", "ecm_name": "Beta", "contract_version": "2.0.0"}),
        encoding="utf-8",
    )
    rc = cmd_list(_ns(contracts_dir=str(contracts_dir)))
    captured = capsys.readouterr()
    assert rc == 0
    assert "x.first" in captured.out
    assert "x.second" in captured.out
    assert "Alpha" in captured.out
    assert "2.0.0" in captured.out


def test_list_skips_invalid_files(tmp_path: Path, capsys) -> None:
    contracts_dir = tmp_path / "contracts"
    contracts_dir.mkdir()
    (contracts_dir / "good.json").write_text(
        json.dumps({"capability": "x.good", "ecm_name": "G", "contract_version": "1.0"}),
        encoding="utf-8",
    )
    (contracts_dir / "broken.json").write_text("not valid json", encoding="utf-8")
    rc = cmd_list(_ns(contracts_dir=str(contracts_dir)))
    captured = capsys.readouterr()
    assert rc == 0
    assert "x.good" in captured.out
    # cannot-read warning should hit stderr but not crash
    assert "cannot read" in captured.err


def test_list_handles_empty_dir(tmp_path: Path, capsys) -> None:
    contracts_dir = tmp_path / "empty"
    contracts_dir.mkdir()
    rc = cmd_list(_ns(contracts_dir=str(contracts_dir)))
    captured = capsys.readouterr()
    assert rc == 0
    assert "no ECM contracts" in captured.out


# -------- inspect --------


def test_inspect_prints_full_manifest(tmp_path: Path, capsys) -> None:
    contracts_dir = tmp_path / "contracts"
    contracts_dir.mkdir()
    payload = {
        "capability": "x.target",
        "ecm_name": "Tester",
        "contract_version": "1.0.0",
        "preconditions": {"foo": True},
    }
    (contracts_dir / "x.json").write_text(json.dumps(payload), encoding="utf-8")

    rc = cmd_inspect(_ns(capability="x.target", contracts_dir=str(contracts_dir)))
    captured = capsys.readouterr()
    assert rc == 0
    assert "x.target" in captured.out
    assert "preconditions" in captured.out


def test_inspect_returns_2_when_missing(tmp_path: Path, capsys) -> None:
    contracts_dir = tmp_path / "contracts"
    contracts_dir.mkdir()
    rc = cmd_inspect(_ns(capability="absent.cap", contracts_dir=str(contracts_dir)))
    assert rc == 2
    captured = capsys.readouterr()
    assert "not found" in captured.err


# -------- argparse glue --------


def test_register_ecm_commands_attaches_subparsers() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command")
    register_ecm_commands(sub)
    args = parser.parse_args(["ecm", "list"])
    assert args.command == "ecm"
    assert args.ecm_command == "list"
    assert callable(args.func)

    args = parser.parse_args(["ecm", "uninstall", "manipulation.fold_and_pinch"])
    assert args.ecm_command == "uninstall"
    assert callable(args.func)


# -------- end-to-end roundtrip --------


def test_package_then_install_roundtrip_preserves_manifest(tmp_path: Path) -> None:
    """Package an ECM, install it, then list — should round-trip cleanly."""
    src = _make_source(tmp_path, capability="manipulation.scoop_filling")
    cmd_package(_ns(source=str(src), output_dir=str(tmp_path)))
    archive = next(tmp_path.glob(f"*{ECM_PACKAGE_EXT}"))

    contracts_dir = tmp_path / "contracts"
    py_dir = tmp_path / "ecm_py"
    cmd_install(
        _ns(package=str(archive), contracts_dir=str(contracts_dir), ecm_py_dir=str(py_dir)),
    )

    json_path = next(contracts_dir.glob("*.json"))
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["capability"] == "manipulation.scoop_filling"
    assert data["ecm_name"] == "DumplingECM"
    assert data["contract_version"] == "1.0.0"


# -------- key / sign / verify CLI --------


def _build_aecm(tmp_path: Path) -> Path:
    """Helper: package an ECM source dir and return the resulting .aecm path."""
    src = _make_source(tmp_path)
    cmd_package(_ns(source=str(src), output_dir=str(tmp_path)))
    return next(tmp_path.glob(f"*{ECM_PACKAGE_EXT}"))


def test_key_generate_writes_keypair(tmp_path: Path) -> None:
    rc = cmd_key_generate(_ns(name="alice", key_dir=str(tmp_path / "keys"), force=False))
    assert rc == 0
    assert (tmp_path / "keys" / "alice.key").is_file()
    assert (tmp_path / "keys" / "alice.key.pub").is_file()


def test_key_generate_refuses_overwrite_without_force(tmp_path: Path) -> None:
    cmd_key_generate(_ns(name="alice", key_dir=str(tmp_path / "keys"), force=False))
    rc = cmd_key_generate(_ns(name="alice", key_dir=str(tmp_path / "keys"), force=False))
    assert rc == 2


def test_key_generate_overwrites_with_force(tmp_path: Path) -> None:
    cmd_key_generate(_ns(name="alice", key_dir=str(tmp_path / "keys"), force=False))
    rc = cmd_key_generate(_ns(name="alice", key_dir=str(tmp_path / "keys"), force=True))
    assert rc == 0


def test_key_generate_rejects_path_traversal_names(tmp_path: Path) -> None:
    """Names containing / or \\ or starting with . are rejected before any
    file is touched — the keys dir is operator infrastructure, not a
    user-supplied filename."""
    with pytest.raises(ValueError):
        cmd_key_generate(_ns(name="../escape", key_dir=str(tmp_path), force=False))


def test_key_list_shows_local_and_trusted(tmp_path: Path, capsys) -> None:
    cmd_key_generate(_ns(name="bob", key_dir=str(tmp_path / "keys"), force=False))
    trusted = tmp_path / "trusted"
    trusted.mkdir()
    # Drop bob's pub into trusted_keys/.
    pub = (tmp_path / "keys" / "bob.key.pub").read_bytes()
    (trusted / "bob.pub").write_bytes(pub)

    rc = cmd_key_list(_ns(key_dir=str(tmp_path / "keys"), trusted_keys_dir=str(trusted)))
    assert rc == 0
    out = capsys.readouterr().out
    assert "bob" in out
    assert "trusted operator keys" in out


def test_sign_then_verify_round_trip(tmp_path: Path) -> None:
    """End-to-end: package → key gen → sign → verify (trusted) → exit 0."""
    archive = _build_aecm(tmp_path)
    keys = tmp_path / "keys"
    cmd_key_generate(_ns(name="alice", key_dir=str(keys), force=False))

    rc = cmd_sign(_ns(package=str(archive), key="alice", key_dir=str(keys)))
    assert rc == 0
    assert archive.with_suffix(archive.suffix + ".sig").is_file()

    trusted = tmp_path / "trusted"
    trusted.mkdir()
    (trusted / "alice.pub").write_bytes((keys / "alice.key.pub").read_bytes())

    rc = cmd_verify(
        _ns(
            package=str(archive),
            sig_path=None,
            trusted_keys_dir=str(trusted),
        )
    )
    assert rc == 0


def test_verify_rejects_untrusted_signer(tmp_path: Path) -> None:
    archive = _build_aecm(tmp_path)
    keys = tmp_path / "keys"
    cmd_key_generate(_ns(name="mallory", key_dir=str(keys), force=False))
    cmd_sign(_ns(package=str(archive), key="mallory", key_dir=str(keys)))

    empty_trust = tmp_path / "empty_trust"
    empty_trust.mkdir()
    rc = cmd_verify(_ns(package=str(archive), sig_path=None, trusted_keys_dir=str(empty_trust)))
    assert rc == 1


def test_verify_rejects_tampered_archive(tmp_path: Path) -> None:
    archive = _build_aecm(tmp_path)
    keys = tmp_path / "keys"
    cmd_key_generate(_ns(name="alice", key_dir=str(keys), force=False))
    cmd_sign(_ns(package=str(archive), key="alice", key_dir=str(keys)))

    # Append a byte after signing.
    archive.write_bytes(archive.read_bytes() + b"x")

    trusted = tmp_path / "trusted"
    trusted.mkdir()
    (trusted / "alice.pub").write_bytes((keys / "alice.key.pub").read_bytes())

    rc = cmd_verify(_ns(package=str(archive), sig_path=None, trusted_keys_dir=str(trusted)))
    assert rc == 1


def test_sign_rejects_missing_archive(tmp_path: Path) -> None:
    keys = tmp_path / "keys"
    cmd_key_generate(_ns(name="alice", key_dir=str(keys), force=False))
    rc = cmd_sign(
        _ns(
            package=str(tmp_path / "does_not_exist.aecm"),
            key="alice",
            key_dir=str(keys),
        )
    )
    assert rc == 2


def test_sign_rejects_missing_key(tmp_path: Path) -> None:
    archive = _build_aecm(tmp_path)
    rc = cmd_sign(_ns(package=str(archive), key="never-generated", key_dir=str(tmp_path / "keys")))
    assert rc == 2


# -------- install signature gate --------


def _signed_archive(tmp_path: Path, key_name: str = "alice") -> tuple[Path, Path]:
    """Build an .aecm + sign it. Returns (archive_path, trusted_keys_dir)."""
    archive = _build_aecm(tmp_path)
    keys = tmp_path / "keys"
    cmd_key_generate(_ns(name=key_name, key_dir=str(keys), force=False))
    cmd_sign(_ns(package=str(archive), key=key_name, key_dir=str(keys)))

    trusted = tmp_path / "trusted"
    trusted.mkdir()
    (trusted / f"{key_name}.pub").write_bytes((keys / f"{key_name}.key.pub").read_bytes())
    return archive, trusted


def test_install_default_mode_warns_on_unsigned_but_continues(tmp_path: Path, capsys) -> None:
    """Legacy posture: unsigned .aecm installs continue with a warning."""
    archive = _build_aecm(tmp_path)
    rc = cmd_install(
        _ns(
            package=str(archive),
            contracts_dir=str(tmp_path / "contracts"),
            ecm_py_dir=str(tmp_path / "ecm_py"),
            trusted_keys_dir=str(tmp_path / "empty_trust"),
            sig_path=None,
            allow_unsigned=False,
        ),
    )
    assert rc == 0
    err = capsys.readouterr().err
    assert "unsigned" in err.lower()


def test_install_strict_mode_rejects_unsigned(tmp_path: Path, monkeypatch) -> None:
    """AEROS_REQUIRE_SIGNED_ECM=1 must reject unsigned packages with exit 3."""
    monkeypatch.setenv("AEROS_REQUIRE_SIGNED_ECM", "1")
    archive = _build_aecm(tmp_path)
    rc = cmd_install(
        _ns(
            package=str(archive),
            contracts_dir=str(tmp_path / "contracts"),
            ecm_py_dir=str(tmp_path / "ecm_py"),
            trusted_keys_dir=str(tmp_path / "empty_trust"),
            sig_path=None,
            allow_unsigned=False,
        ),
    )
    assert rc == 3


def test_install_strict_mode_accepts_signed_and_trusted(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AEROS_REQUIRE_SIGNED_ECM", "1")
    archive, trusted = _signed_archive(tmp_path)
    rc = cmd_install(
        _ns(
            package=str(archive),
            contracts_dir=str(tmp_path / "contracts"),
            ecm_py_dir=str(tmp_path / "ecm_py"),
            trusted_keys_dir=str(trusted),
            sig_path=None,
            allow_unsigned=False,
        ),
    )
    assert rc == 0


def test_install_strict_mode_rejects_untrusted_signer(tmp_path: Path, monkeypatch) -> None:
    """Cryptographically valid sig but signer not in trust dir → reject."""
    monkeypatch.setenv("AEROS_REQUIRE_SIGNED_ECM", "1")
    archive, _trusted = _signed_archive(tmp_path)
    empty = tmp_path / "empty_trust"
    empty.mkdir()
    rc = cmd_install(
        _ns(
            package=str(archive),
            contracts_dir=str(tmp_path / "contracts"),
            ecm_py_dir=str(tmp_path / "ecm_py"),
            trusted_keys_dir=str(empty),
            sig_path=None,
            allow_unsigned=False,
        ),
    )
    assert rc == 3


def test_install_always_rejects_tampered_signature(tmp_path: Path, monkeypatch) -> None:
    """Tampered archives reject regardless of strict mode — there is never
    a 'warn-and-continue' for cryptographic invalidity."""
    monkeypatch.delenv("AEROS_REQUIRE_SIGNED_ECM", raising=False)
    archive, trusted = _signed_archive(tmp_path)
    archive.write_bytes(archive.read_bytes() + b"tamper")
    rc = cmd_install(
        _ns(
            package=str(archive),
            contracts_dir=str(tmp_path / "contracts"),
            ecm_py_dir=str(tmp_path / "ecm_py"),
            trusted_keys_dir=str(trusted),
            sig_path=None,
            allow_unsigned=False,
        ),
    )
    assert rc == 3


def test_install_allow_unsigned_overrides_strict_env(tmp_path: Path, monkeypatch) -> None:
    """--allow-unsigned is strictly stronger than the env strict mode."""
    monkeypatch.setenv("AEROS_REQUIRE_SIGNED_ECM", "1")
    archive = _build_aecm(tmp_path)
    rc = cmd_install(
        _ns(
            package=str(archive),
            contracts_dir=str(tmp_path / "contracts"),
            ecm_py_dir=str(tmp_path / "ecm_py"),
            trusted_keys_dir=str(tmp_path / "empty_trust"),
            sig_path=None,
            allow_unsigned=True,
        ),
    )
    assert rc == 0
