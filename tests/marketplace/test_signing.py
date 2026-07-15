"""Tests for src/aeros/marketplace/signing.py — Ed25519 keypair, sign,
verify, .sig envelope, and trust resolution.

These are pure-unit tests against the module surface; the CLI behaviour
and install gate are covered separately in tests/cli/.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from aeros.marketplace.signing import (
    SIG_ALGORITHM,
    SIG_FILE_SUFFIX,
    SIG_SCHEMA_VERSION,
    KeyFormatError,
    Keypair,
    SignatureEnvelope,
    SignatureFileError,
    compute_aecm_digest,
    load_private_key,
    load_public_key,
    sign_aecm,
    sign_payload,
    verify_aecm,
    verify_signature,
)

# ---------------------------------------------------------------------------
# Keypair
# ---------------------------------------------------------------------------


def test_keypair_generate_produces_correct_lengths() -> None:
    kp = Keypair.generate()
    assert len(kp.private_key_bytes) == 32
    assert len(kp.public_key_bytes) == 32


def test_keypair_save_and_load_round_trip(tmp_path: Path) -> None:
    kp = Keypair.generate()
    private_path = tmp_path / "foo.key"
    kp.save(private_path=private_path)

    public_path = tmp_path / "foo.key.pub"
    assert private_path.is_file()
    assert public_path.is_file()

    loaded_priv = load_private_key(private_path)
    loaded_pub = load_public_key(public_path)
    assert loaded_priv == kp.private_key_bytes
    assert loaded_pub == kp.public_key_bytes


def test_keypair_save_sets_mode_0600(tmp_path: Path) -> None:
    """Private key file must not be readable / writable by group or other."""
    kp = Keypair.generate()
    private_path = tmp_path / "secure.key"
    kp.save(private_path=private_path)

    mode = private_path.stat().st_mode & 0o777
    assert mode == 0o600, f"expected 0600, got 0o{mode:o}"


def test_load_private_key_rejects_non_ed25519(tmp_path: Path) -> None:
    bogus = tmp_path / "bogus.key"
    bogus.write_text("-----BEGIN GARBAGE-----\nnot a key\n-----END GARBAGE-----\n")
    with pytest.raises(KeyFormatError):
        load_private_key(bogus)


def test_load_public_key_rejects_non_ed25519(tmp_path: Path) -> None:
    bogus = tmp_path / "bogus.pub"
    bogus.write_text("-----BEGIN GARBAGE-----\nnot a key\n-----END GARBAGE-----\n")
    with pytest.raises(KeyFormatError):
        load_public_key(bogus)


# ---------------------------------------------------------------------------
# Sign / verify primitives
# ---------------------------------------------------------------------------


def test_sign_and_verify_round_trip() -> None:
    kp = Keypair.generate()
    payload = b"the quick brown fox"
    sig = sign_payload(kp.private_key_bytes, payload)
    assert len(sig) == 64
    assert verify_signature(kp.public_key_bytes, payload, sig) is True


def test_verify_rejects_wrong_payload() -> None:
    kp = Keypair.generate()
    sig = sign_payload(kp.private_key_bytes, b"original")
    assert verify_signature(kp.public_key_bytes, b"tampered", sig) is False


def test_verify_rejects_wrong_pubkey() -> None:
    kp = Keypair.generate()
    other = Keypair.generate()
    sig = sign_payload(kp.private_key_bytes, b"data")
    assert verify_signature(other.public_key_bytes, b"data", sig) is False


def test_verify_rejects_garbage_signature() -> None:
    kp = Keypair.generate()
    assert verify_signature(kp.public_key_bytes, b"data", b"x" * 64) is False


def test_sign_payload_rejects_bad_key_length() -> None:
    with pytest.raises(KeyFormatError):
        sign_payload(b"too short", b"data")


def test_compute_aecm_digest_is_stable(tmp_path: Path) -> None:
    pkg = tmp_path / "x.aecm"
    pkg.write_bytes(b"some content")
    d1 = compute_aecm_digest(pkg)
    d2 = compute_aecm_digest(pkg)
    assert d1 == d2
    assert len(d1) == 32  # SHA-256


def test_compute_aecm_digest_changes_on_modification(tmp_path: Path) -> None:
    pkg = tmp_path / "x.aecm"
    pkg.write_bytes(b"original")
    before = compute_aecm_digest(pkg)
    pkg.write_bytes(b"modified")
    after = compute_aecm_digest(pkg)
    assert before != after


# ---------------------------------------------------------------------------
# .sig envelope JSON contract
# ---------------------------------------------------------------------------


def test_signature_envelope_json_round_trip() -> None:
    env = SignatureEnvelope.single_signer(
        aecm_sha256_hex="aa" * 32,
        signature_hex="bb" * 64,
        signer_pubkey_hex="cc" * 32,
        signed_at="2026-04-30T00:00:00+00:00",
        signer_name="alice",
    )
    text = env.to_json()
    parsed = SignatureEnvelope.from_json(text)
    assert parsed == env
    # Back-compat property accessors still work.
    assert parsed.signature_hex == "bb" * 64
    assert parsed.signer_pubkey_hex == "cc" * 32
    assert parsed.signer_name == "alice"


def test_signature_envelope_accepts_legacy_v1() -> None:
    """V1 envelopes already shipped to operators must still verify."""
    text = json.dumps(
        {
            "schema_version": "v1",
            "algorithm": "ed25519",
            "aecm_sha256": "aa" * 32,
            "signature": "bb" * 64,
            "signer_pubkey": "cc" * 32,
            "signed_at": "2026-01-01T00:00:00+00:00",
            "signer_name": "alice",
        }
    )
    env = SignatureEnvelope.from_json(text)
    assert env.schema_version == "v1"
    assert len(env.signatures) == 1
    assert env.signature_hex == "bb" * 64
    assert env.signer_pubkey_hex == "cc" * 32
    assert env.quorum_policy is None


def test_signature_envelope_rejects_missing_fields() -> None:
    text = json.dumps({"schema_version": "v1", "algorithm": "ed25519"})
    with pytest.raises(SignatureFileError):
        SignatureEnvelope.from_json(text)


def test_signature_envelope_rejects_unknown_schema_version() -> None:
    text = json.dumps(
        {
            "schema_version": "v999",
            "algorithm": "ed25519",
            "aecm_sha256": "aa" * 32,
            "signature": "bb" * 64,
            "signer_pubkey": "cc" * 32,
            "signed_at": "now",
        }
    )
    with pytest.raises(SignatureFileError, match="schema_version"):
        SignatureEnvelope.from_json(text)


def test_signature_envelope_rejects_unknown_algorithm() -> None:
    text = json.dumps(
        {
            "schema_version": "v2",
            "algorithm": "rsa",
            "aecm_sha256": "aa" * 32,
            "signatures": [
                {
                    "signature": "bb" * 64,
                    "signer_pubkey": "cc" * 32,
                    "signed_at": "now",
                }
            ],
            "quorum_policy": None,
        }
    )
    with pytest.raises(SignatureFileError, match="algorithm"):
        SignatureEnvelope.from_json(text)


def test_signature_envelope_rejects_invalid_json() -> None:
    with pytest.raises(SignatureFileError, match="JSON"):
        SignatureEnvelope.from_json("not json {")


# ---------------------------------------------------------------------------
# sign_aecm + verify_aecm: end-to-end across .sig file
# ---------------------------------------------------------------------------


@pytest.fixture
def workspace(tmp_path: Path) -> dict[str, Path]:
    """A scratch dir with an .aecm and an Ed25519 keypair ready to use."""
    aecm = tmp_path / "test.aecm"
    aecm.write_bytes(b"PK\x03\x04" + os.urandom(2048))

    key_dir = tmp_path / "keys"
    kp = Keypair.generate()
    kp.save(private_path=key_dir / "alice.key")

    trust = tmp_path / "trust"
    trust.mkdir()

    return {
        "aecm": aecm,
        "private_path": key_dir / "alice.key",
        "public_path": key_dir / "alice.key.pub",
        "trust_dir": trust,
        "private_bytes": kp.private_key_bytes,
        "public_bytes": kp.public_key_bytes,
    }


def test_sign_aecm_writes_sig_file_next_to_archive(workspace) -> None:
    sig_path = sign_aecm(
        workspace["aecm"],
        private_key_bytes=workspace["private_bytes"],
        public_key_bytes=workspace["public_bytes"],
        signer_name="alice",
    )
    assert sig_path == workspace["aecm"].with_suffix(workspace["aecm"].suffix + SIG_FILE_SUFFIX)
    envelope = SignatureEnvelope.from_json(sig_path.read_text(encoding="utf-8"))
    assert envelope.signer_name == "alice"
    assert envelope.signer_pubkey_hex == workspace["public_bytes"].hex()


def test_verify_aecm_no_signature_file(workspace) -> None:
    result = verify_aecm(workspace["aecm"], trusted_keys_dir=workspace["trust_dir"])
    assert result.valid is False
    assert "signature file not found" in (result.error or "")


def test_verify_aecm_valid_but_untrusted(workspace) -> None:
    sign_aecm(
        workspace["aecm"],
        private_key_bytes=workspace["private_bytes"],
        public_key_bytes=workspace["public_bytes"],
        signer_name="alice",
    )
    result = verify_aecm(workspace["aecm"], trusted_keys_dir=workspace["trust_dir"])
    assert result.valid is True
    assert result.trusted is False
    assert result.matched_trusted_key_path is None
    assert result.signer_name == "alice"


def test_verify_aecm_valid_and_trusted(workspace) -> None:
    sign_aecm(
        workspace["aecm"],
        private_key_bytes=workspace["private_bytes"],
        public_key_bytes=workspace["public_bytes"],
        signer_name="alice",
    )
    # Drop the public key into the trust dir.
    (workspace["trust_dir"] / "alice.pub").write_bytes(workspace["public_path"].read_bytes())

    result = verify_aecm(workspace["aecm"], trusted_keys_dir=workspace["trust_dir"])
    assert result.valid is True
    assert result.trusted is True
    assert result.matched_trusted_key_path is not None
    assert result.matched_trusted_key_path.name == "alice.pub"


def test_verify_aecm_detects_tamper(workspace) -> None:
    sign_aecm(
        workspace["aecm"],
        private_key_bytes=workspace["private_bytes"],
        public_key_bytes=workspace["public_bytes"],
    )
    # Modify the archive after signing.
    workspace["aecm"].write_bytes(workspace["aecm"].read_bytes() + b"tamper")

    result = verify_aecm(workspace["aecm"], trusted_keys_dir=workspace["trust_dir"])
    assert result.valid is False
    assert "digest mismatch" in (result.error or "")


def test_verify_aecm_rejects_forged_signature(workspace, tmp_path) -> None:
    """A signature file claiming a different signer's pubkey but signed with
    the wrong private key must fail the cryptographic check."""
    sign_aecm(
        workspace["aecm"],
        private_key_bytes=workspace["private_bytes"],
        public_key_bytes=workspace["public_bytes"],
    )

    # Hand-edit the sig: replace the (sole) signature with random bytes.
    sig_path = workspace["aecm"].with_suffix(workspace["aecm"].suffix + SIG_FILE_SUFFIX)
    data = json.loads(sig_path.read_text(encoding="utf-8"))
    data["signatures"][0]["signature"] = "ff" * 64
    sig_path.write_text(json.dumps(data), encoding="utf-8")

    result = verify_aecm(workspace["aecm"], trusted_keys_dir=workspace["trust_dir"])
    assert result.valid is False
    assert "signature does not verify" in (result.error or "")


def test_verify_aecm_skips_unparseable_trust_files(workspace) -> None:
    """A .pub in trust_dir that doesn't parse as Ed25519 should be silently
    skipped, not raise — bridge admins drop in keys carelessly."""
    sign_aecm(
        workspace["aecm"],
        private_key_bytes=workspace["private_bytes"],
        public_key_bytes=workspace["public_bytes"],
    )
    (workspace["trust_dir"] / "garbage.pub").write_text("nonsense\n")
    (workspace["trust_dir"] / "alice.pub").write_bytes(workspace["public_path"].read_bytes())

    result = verify_aecm(workspace["aecm"], trusted_keys_dir=workspace["trust_dir"])
    assert result.valid is True
    assert result.trusted is True


def test_verify_aecm_records_note_on_empty_trust_dir(workspace) -> None:
    sign_aecm(
        workspace["aecm"],
        private_key_bytes=workspace["private_bytes"],
        public_key_bytes=workspace["public_bytes"],
    )
    result = verify_aecm(workspace["aecm"], trusted_keys_dir=workspace["trust_dir"])
    assert result.trusted is False
    assert any("no usable PEMs" in note for note in result.notes)
