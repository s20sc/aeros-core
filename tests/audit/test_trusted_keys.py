"""aeros.audit.trusted_keys — pubkey directory + resident-key bootstrap.

These tests pin behaviour-equivalence with the previous private helpers
in ``aeros.cli.migrate``: an extraction is only safe if
``load_trusted_pubkeys`` and ``ensure_resident_keypair`` round-trip
through the same on-disk shapes the migrate CLI used to write.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from aeros.audit.trusted_keys import (
    DEFAULT_RESIDENT_KEY_PATH,
    DEFAULT_TRUSTED_KEYS_DIR,
    ensure_resident_keypair,
    is_trusted_pubkey,
    load_trusted_pubkeys,
)
from aeros.marketplace.signing import Keypair, load_public_key

# ------------------------------ defaults ------------------------------ #


def test_default_paths_match_bridge_layout() -> None:
    """The shared defaults match the AEROS design deployment layout."""
    assert DEFAULT_RESIDENT_KEY_PATH == Path("~/.aeros/keys/export_signing.key").expanduser()
    assert DEFAULT_TRUSTED_KEYS_DIR == Path("~/.aeros/trusted_keys").expanduser()


# ------------------------------ load_trusted_pubkeys ------------------------------ #


def test_load_trusted_pubkeys_returns_empty_for_missing_dir(tmp_path: Path) -> None:
    assert load_trusted_pubkeys(tmp_path / "does-not-exist") == {}


def test_load_trusted_pubkeys_returns_empty_for_empty_dir(tmp_path: Path) -> None:
    (tmp_path / "trusted").mkdir()
    assert load_trusted_pubkeys(tmp_path / "trusted") == {}


def test_load_trusted_pubkeys_indexes_pem_files(tmp_path: Path) -> None:
    trusted = tmp_path / "trusted"
    trusted.mkdir()
    kp_a = Keypair.generate()
    kp_b = Keypair.generate()
    kp_a.save(private_path=tmp_path / "a.key", public_path=trusted / "a.pub")
    kp_b.save(private_path=tmp_path / "b.key", public_path=trusted / "b.pub")
    out = load_trusted_pubkeys(trusted)
    assert kp_a.public_key_hex in out
    assert kp_b.public_key_hex in out
    assert out[kp_a.public_key_hex].name == "a.pub"


def test_load_trusted_pubkeys_skips_non_pem_files(tmp_path: Path) -> None:
    trusted = tmp_path / "trusted"
    trusted.mkdir()
    kp = Keypair.generate()
    kp.save(private_path=tmp_path / "k.key", public_path=trusted / "k.pub")
    (trusted / "garbage.pub").write_text("not-a-pem-file", encoding="utf-8")
    out = load_trusted_pubkeys(trusted)
    assert list(out.keys()) == [kp.public_key_hex]


def test_is_trusted_pubkey_helper(tmp_path: Path) -> None:
    trusted = tmp_path / "trusted"
    trusted.mkdir()
    kp = Keypair.generate()
    kp.save(private_path=tmp_path / "k.key", public_path=trusted / "k.pub")
    other = Keypair.generate()
    assert is_trusted_pubkey(trusted, kp.public_key_hex) is True
    assert is_trusted_pubkey(trusted, other.public_key_hex) is False


# ------------------------------ ensure_resident_keypair ------------------------------ #


def test_ensure_resident_keypair_loads_existing(tmp_path: Path) -> None:
    """When the key file exists, return its bytes — never regenerate."""
    kp = Keypair.generate()
    key_path = tmp_path / "resident.key"
    pub_path = tmp_path / "resident.key.pub"
    kp.save(private_path=key_path, public_path=pub_path)

    priv, pub = ensure_resident_keypair(
        key_path,
        trusted_keys_dir=tmp_path / "trusted",
        auto_generate=False,
    )
    assert priv == kp.private_key_bytes
    assert pub == kp.public_key_bytes


def test_ensure_resident_keypair_generates_when_missing(tmp_path: Path) -> None:
    """``auto_generate=True`` writes a fresh keypair AND seeds trusted_keys/."""
    key_path = tmp_path / "keys" / "resident.key"
    trusted_dir = tmp_path / "trusted"

    priv, pub = ensure_resident_keypair(
        key_path,
        trusted_keys_dir=trusted_dir,
        auto_generate=True,
    )
    assert len(priv) == 32
    assert len(pub) == 32
    assert key_path.exists()
    assert (key_path.parent / "resident.key.pub").exists()
    # Self-trust: the generated pubkey is dropped into trusted_keys/.
    assert (trusted_dir / "resident.pub").exists()
    assert load_public_key(trusted_dir / "resident.pub") == pub
    # Mode 0600 on the private key (mode comparison is octal-aware).
    assert (key_path.stat().st_mode & 0o777) == 0o600


def test_ensure_resident_keypair_raises_when_missing_without_auto(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        ensure_resident_keypair(
            tmp_path / "absent.key",
            trusted_keys_dir=tmp_path / "trusted",
            auto_generate=False,
        )


def test_ensure_resident_keypair_recomputes_pub_from_priv_when_pub_missing(
    tmp_path: Path,
) -> None:
    """Existing private key with no .pub sidecar reconstructs the pub deterministically."""
    kp = Keypair.generate()
    key_path = tmp_path / "resident.key"
    kp.save(private_path=key_path)
    # Remove the auto-saved .pub so the helper has to recompute.
    pub_path = tmp_path / "resident.key.pub"
    if pub_path.exists():
        os.remove(pub_path)

    priv, pub = ensure_resident_keypair(
        key_path,
        trusted_keys_dir=tmp_path / "trusted",
        auto_generate=False,
    )
    assert priv == kp.private_key_bytes
    assert pub == kp.public_key_bytes
