"""Tests for the multi-signer k-of-n quorum extension to ECM signing.

Covers the v2 envelope (``SignatureEntry`` list + optional
``quorum_policy`` hint), the bridge-side policy loader, append-style
co-signing, and ``verify_aecm(quorum=k)`` semantics across the three
policies covered by the design (1-of-1, 2-of-3, 3-of-3).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from aeros.marketplace.signing import (
    SIG_FILE_SUFFIX,
    SIG_SCHEMA_VERSION,
    Keypair,
    QuorumPolicy,
    QuorumPolicyError,
    SignatureEntry,
    SignatureEnvelope,
    SignatureFileError,
    finalize_quorum_policy,
    load_bridge_quorum_policy,
    sign_aecm,
    verify_aecm,
)

# ---------------------------------------------------------------------------
# Test fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def aecm(tmp_path: Path) -> Path:
    pkg = tmp_path / "quorum_test.aecm"
    pkg.write_bytes(b"PK\x03\x04" + os.urandom(4096))
    return pkg


@pytest.fixture
def signers(tmp_path: Path) -> list[dict[str, object]]:
    """Three publisher keypairs with PEM files on disk."""
    out: list[dict[str, object]] = []
    for name in ("alice", "bob", "carol"):
        kp = Keypair.generate()
        priv_path = tmp_path / "keys" / f"{name}.key"
        kp.save(private_path=priv_path)
        out.append(
            {
                "name": name,
                "priv": kp.private_key_bytes,
                "pub": kp.public_key_bytes,
                "pub_pem": priv_path.with_suffix(".key.pub"),
            }
        )
    return out


@pytest.fixture
def trust_dir(tmp_path: Path) -> Path:
    d = tmp_path / "trust"
    d.mkdir()
    return d


def _trust(signer: dict[str, object], trust_dir: Path) -> None:
    """Drop a signer's public PEM into the bridge trust dir."""
    src: Path = signer["pub_pem"]  # type: ignore[assignment]
    (trust_dir / f"{signer['name']}.pub").write_bytes(src.read_bytes())


def _sign_with(aecm: Path, signer: dict[str, object], *, append: bool = False) -> Path:
    return sign_aecm(
        aecm,
        private_key_bytes=signer["priv"],  # type: ignore[arg-type]
        public_key_bytes=signer["pub"],  # type: ignore[arg-type]
        signer_name=signer["name"],  # type: ignore[arg-type]
        append=append,
    )


# ---------------------------------------------------------------------------
# QuorumPolicy dataclass
# ---------------------------------------------------------------------------


def test_quorum_policy_parse_valid() -> None:
    assert QuorumPolicy.parse("2_of_3") == QuorumPolicy(k=2, n=3)
    assert QuorumPolicy.parse("1_of_1") == QuorumPolicy.single_signer()
    assert QuorumPolicy.parse("  3_of_5  ") == QuorumPolicy(k=3, n=5)


def test_quorum_policy_parse_rejects_bad_format() -> None:
    with pytest.raises(QuorumPolicyError):
        QuorumPolicy.parse("2/3")
    with pytest.raises(QuorumPolicyError):
        QuorumPolicy.parse("k_of_n")


def test_quorum_policy_rejects_k_gt_n() -> None:
    with pytest.raises(QuorumPolicyError):
        QuorumPolicy(k=4, n=3)


def test_quorum_policy_rejects_nonpositive() -> None:
    with pytest.raises(QuorumPolicyError):
        QuorumPolicy(k=0, n=1)
    with pytest.raises(QuorumPolicyError):
        QuorumPolicy(k=1, n=0)


def test_quorum_policy_as_spec_roundtrip() -> None:
    p = QuorumPolicy(k=2, n=3)
    assert QuorumPolicy.parse(p.as_spec()) == p


# ---------------------------------------------------------------------------
# Bridge quorum policy file loader
# ---------------------------------------------------------------------------


def test_load_bridge_quorum_policy_missing_file_defaults_to_1_of_1(
    tmp_path: Path,
) -> None:
    """No file shipped → legacy single-signer posture."""
    policy = load_bridge_quorum_policy(tmp_path / "nope.yaml")
    assert policy == QuorumPolicy.single_signer()


def test_load_bridge_quorum_policy_reads_k_of_n_yaml(tmp_path: Path) -> None:
    path = tmp_path / "quorum_policy.yaml"
    path.write_text(
        "schema_version: v2\nquorum:\n  k: 2\n  n: 3\n",
        encoding="utf-8",
    )
    assert load_bridge_quorum_policy(path) == QuorumPolicy(k=2, n=3)


def test_load_bridge_quorum_policy_reads_json(tmp_path: Path) -> None:
    """JSON is also accepted; YAML and JSON share the key layout."""
    path = tmp_path / "policy.json"
    path.write_text(
        json.dumps({"schema_version": "v2", "quorum": {"k": 3, "n": 3}}),
        encoding="utf-8",
    )
    assert load_bridge_quorum_policy(path) == QuorumPolicy(k=3, n=3)


def test_load_bridge_quorum_policy_rejects_missing_keys(tmp_path: Path) -> None:
    path = tmp_path / "broken.yaml"
    path.write_text("schema_version: v2\nquorum:\n  k: 2\n", encoding="utf-8")
    with pytest.raises(QuorumPolicyError):
        load_bridge_quorum_policy(path)


def test_bridge_default_policy_is_1_of_1() -> None:
    """The shipped bridge/configs/quorum_policy.yaml must be 1-of-1.

    Strict regression: the default install posture must remain legacy so
    existing v1 envelopes keep installing without a config flip.
    """
    repo_root = Path(__file__).resolve().parents[2]
    path = repo_root / "bridge" / "configs" / "quorum_policy.yaml"
    policy = load_bridge_quorum_policy(path)
    assert policy == QuorumPolicy.single_signer()


# ---------------------------------------------------------------------------
# SignatureEnvelope v2 wire format
# ---------------------------------------------------------------------------


def test_envelope_v2_round_trip_multi_signer() -> None:
    env = SignatureEnvelope(
        schema_version=SIG_SCHEMA_VERSION,
        algorithm="ed25519",
        aecm_sha256_hex="aa" * 32,
        signatures=(
            SignatureEntry("11" * 64, "12" * 32, "2026-05-01T00:00:00+00:00", "alice"),
            SignatureEntry("21" * 64, "22" * 32, "2026-05-02T00:00:00+00:00", "bob"),
        ),
        quorum_policy="2_of_3",
    )
    parsed = SignatureEnvelope.from_json(env.to_json())
    assert parsed == env
    assert len(parsed.signatures) == 2
    assert parsed.quorum_policy == "2_of_3"


def test_envelope_v2_serialization_uses_signatures_list() -> None:
    env = SignatureEnvelope.single_signer(
        aecm_sha256_hex="aa" * 32,
        signature_hex="bb" * 64,
        signer_pubkey_hex="cc" * 32,
        signed_at="now",
        signer_name="alice",
    )
    data = json.loads(env.to_json())
    assert "signatures" in data
    assert "signature" not in data  # v2 has no top-level "signature" key
    assert isinstance(data["signatures"], list)
    assert data["signatures"][0]["signer_pubkey"] == "cc" * 32


def test_envelope_v2_rejects_empty_signatures_list() -> None:
    text = json.dumps(
        {
            "schema_version": "v2",
            "algorithm": "ed25519",
            "aecm_sha256": "aa" * 32,
            "signatures": [],
        }
    )
    with pytest.raises(SignatureFileError, match="signatures"):
        SignatureEnvelope.from_json(text)


def test_envelope_v2_rejects_entry_missing_fields() -> None:
    text = json.dumps(
        {
            "schema_version": "v2",
            "algorithm": "ed25519",
            "aecm_sha256": "aa" * 32,
            "signatures": [{"signature": "bb" * 64}],
        }
    )
    with pytest.raises(SignatureFileError):
        SignatureEnvelope.from_json(text)


# ---------------------------------------------------------------------------
# sign_aecm with append: building a multi-signer envelope
# ---------------------------------------------------------------------------


def test_sign_aecm_append_builds_multi_signer_envelope(aecm: Path, signers) -> None:
    _sign_with(aecm, signers[0])
    _sign_with(aecm, signers[1], append=True)
    _sign_with(aecm, signers[2], append=True)

    sig_path = aecm.with_suffix(aecm.suffix + SIG_FILE_SUFFIX)
    env = SignatureEnvelope.from_json(sig_path.read_text(encoding="utf-8"))
    assert len(env.signatures) == 3
    pubkeys = {entry.signer_pubkey_hex for entry in env.signatures}
    assert pubkeys == {signers[i]["pub"].hex() for i in range(3)}


def test_sign_aecm_append_replaces_same_signer_idempotently(aecm: Path, signers) -> None:
    """Signing twice with the same key should not produce duplicate entries."""
    _sign_with(aecm, signers[0])
    _sign_with(aecm, signers[1], append=True)
    _sign_with(aecm, signers[0], append=True)  # re-sign alice

    sig_path = aecm.with_suffix(aecm.suffix + SIG_FILE_SUFFIX)
    env = SignatureEnvelope.from_json(sig_path.read_text(encoding="utf-8"))
    assert len(env.signatures) == 2


def test_sign_aecm_append_refuses_when_digest_changed(aecm: Path, signers) -> None:
    """Appending onto an envelope for a different archive must fail."""
    _sign_with(aecm, signers[0])
    aecm.write_bytes(aecm.read_bytes() + b"tampered")
    with pytest.raises(SignatureFileError, match="digest"):
        _sign_with(aecm, signers[1], append=True)


def test_finalize_quorum_policy_stamps_envelope(aecm: Path, signers) -> None:
    _sign_with(aecm, signers[0])
    _sign_with(aecm, signers[1], append=True)
    sig_path = aecm.with_suffix(aecm.suffix + SIG_FILE_SUFFIX)
    finalize_quorum_policy(sig_path, policy="2_of_3")
    env = SignatureEnvelope.from_json(sig_path.read_text(encoding="utf-8"))
    assert env.quorum_policy == "2_of_3"


def test_finalize_quorum_policy_rejects_bad_spec(aecm: Path, signers) -> None:
    _sign_with(aecm, signers[0])
    sig_path = aecm.with_suffix(aecm.suffix + SIG_FILE_SUFFIX)
    with pytest.raises(QuorumPolicyError):
        finalize_quorum_policy(sig_path, policy="not_a_policy")


# ---------------------------------------------------------------------------
# verify_aecm quorum semantics — the headline regression tests
# ---------------------------------------------------------------------------


def test_multi_signature_quorum_2_of_3_accepts_when_2_trusted(
    aecm: Path, signers, trust_dir: Path
) -> None:
    """2 of 3 publishers trust => install gate accepts under k=2."""
    _sign_with(aecm, signers[0])
    _sign_with(aecm, signers[1], append=True)
    _sign_with(aecm, signers[2], append=True)
    _trust(signers[0], trust_dir)
    _trust(signers[1], trust_dir)

    result = verify_aecm(aecm, trusted_keys_dir=trust_dir, quorum=2)
    assert result.valid is True
    assert result.trusted is True
    assert result.crypto_valid_count == 3
    assert result.trusted_count == 2
    assert result.quorum_required == 2


def test_multi_signature_quorum_2_of_3_rejects_when_only_1_trusted(
    aecm: Path, signers, trust_dir: Path
) -> None:
    """1 of 3 trusted < k=2 => install gate rejects."""
    _sign_with(aecm, signers[0])
    _sign_with(aecm, signers[1], append=True)
    _sign_with(aecm, signers[2], append=True)
    _trust(signers[0], trust_dir)

    result = verify_aecm(aecm, trusted_keys_dir=trust_dir, quorum=2)
    assert result.valid is True  # all 3 sigs verify cryptographically
    assert result.trusted is False
    assert result.trusted_count == 1


def test_multi_signature_quorum_3_of_3_rejects_when_any_untrusted(
    aecm: Path, signers, trust_dir: Path
) -> None:
    """3-of-3 is unanimous: a single untrusted signer fails the quorum."""
    _sign_with(aecm, signers[0])
    _sign_with(aecm, signers[1], append=True)
    _sign_with(aecm, signers[2], append=True)
    _trust(signers[0], trust_dir)
    _trust(signers[1], trust_dir)
    # carol untrusted

    result = verify_aecm(aecm, trusted_keys_dir=trust_dir, quorum=3)
    assert result.trusted is False
    assert result.trusted_count == 2


def test_multi_signature_quorum_3_of_3_accepts_when_all_trusted(
    aecm: Path, signers, trust_dir: Path
) -> None:
    _sign_with(aecm, signers[0])
    _sign_with(aecm, signers[1], append=True)
    _sign_with(aecm, signers[2], append=True)
    for s in signers:
        _trust(s, trust_dir)

    result = verify_aecm(aecm, trusted_keys_dir=trust_dir, quorum=3)
    assert result.trusted is True
    assert result.trusted_count == 3


def test_single_signer_backward_compat_quorum_1(aecm: Path, signers, trust_dir: Path) -> None:
    """A legacy single-signer install with the default 1-of-1 policy."""
    _sign_with(aecm, signers[0])
    _trust(signers[0], trust_dir)
    result = verify_aecm(aecm, trusted_keys_dir=trust_dir, quorum=1)
    assert result.valid is True
    assert result.trusted is True
    assert result.trusted_count == 1


def test_quorum_rejects_when_one_signature_forged(aecm: Path, signers, trust_dir: Path) -> None:
    """If one of three signatures is forged, only 2 valid sigs count."""
    _sign_with(aecm, signers[0])
    _sign_with(aecm, signers[1], append=True)
    _sign_with(aecm, signers[2], append=True)
    for s in signers:
        _trust(s, trust_dir)

    sig_path = aecm.with_suffix(aecm.suffix + SIG_FILE_SUFFIX)
    data = json.loads(sig_path.read_text(encoding="utf-8"))
    for entry in data["signatures"]:
        if entry["signer_pubkey"] == signers[2]["pub"].hex():
            entry["signature"] = "ff" * 64
    sig_path.write_text(json.dumps(data), encoding="utf-8")

    # Under 2-of-3 the package is still acceptable: alice + bob are valid.
    r2 = verify_aecm(aecm, trusted_keys_dir=trust_dir, quorum=2)
    assert r2.valid is True
    assert r2.trusted is True
    assert r2.crypto_valid_count == 2
    assert r2.trusted_count == 2

    # Under 3-of-3 the package is rejected.
    r3 = verify_aecm(aecm, trusted_keys_dir=trust_dir, quorum=3)
    assert r3.valid is False
    assert r3.trusted is False


def test_quorum_signature_order_does_not_matter(aecm: Path, signers, trust_dir: Path) -> None:
    """Bridges must accept signatures in any order — append order is opportunistic."""
    _sign_with(aecm, signers[2])  # carol first
    _sign_with(aecm, signers[0], append=True)  # alice second
    _sign_with(aecm, signers[1], append=True)  # bob last
    for s in signers:
        _trust(s, trust_dir)

    result = verify_aecm(aecm, trusted_keys_dir=trust_dir, quorum=2)
    assert result.valid is True
    assert result.trusted is True
    assert result.trusted_count == 3


def test_verify_aecm_rejects_quorum_zero(aecm: Path, signers, trust_dir: Path) -> None:
    _sign_with(aecm, signers[0])
    with pytest.raises(QuorumPolicyError):
        verify_aecm(aecm, trusted_keys_dir=trust_dir, quorum=0)


def test_quorum_tamper_detection_unchanged_under_multi_sig(
    aecm: Path, signers, trust_dir: Path
) -> None:
    """Archive tamper must reject regardless of quorum size."""
    _sign_with(aecm, signers[0])
    _sign_with(aecm, signers[1], append=True)
    _sign_with(aecm, signers[2], append=True)
    for s in signers:
        _trust(s, trust_dir)

    aecm.write_bytes(aecm.read_bytes() + b"\x00malicious")

    for k in (1, 2, 3):
        result = verify_aecm(aecm, trusted_keys_dir=trust_dir, quorum=k)
        assert result.valid is False
        assert "digest mismatch" in (result.error or "")


# ---------------------------------------------------------------------------
# Envelope size regression test ( prediction: ~1000B for 3-of-3)
# ---------------------------------------------------------------------------


def test_multi_signature_envelope_size_3_of_3_threshold(aecm: Path, signers) -> None:
    """The design target is that a 3-of-3 envelope sits ~1000 bytes.

    The regression tolerance is generous (800–1300 B) — it guards against
    accidental field bloat (e.g. embedding the trust chain inline) while
    leaving room for ISO timestamp jitter.
    """
    _sign_with(aecm, signers[0])
    _sign_with(aecm, signers[1], append=True)
    _sign_with(aecm, signers[2], append=True)
    sig_path = aecm.with_suffix(aecm.suffix + SIG_FILE_SUFFIX)
    size = len(sig_path.read_bytes())
    assert 800 <= size <= 1300, (
        f"3-of-3 envelope is {size} bytes — outside expected [800, 1300]; "
        "did an unrelated change embed extra metadata on each signer?"
    )

    one_sig_aecm = aecm.parent / "one.aecm"
    one_sig_aecm.write_bytes(aecm.read_bytes())
    _sign_with(one_sig_aecm, signers[0])
    size_1 = len((one_sig_aecm.with_suffix(one_sig_aecm.suffix + SIG_FILE_SUFFIX)).read_bytes())
    assert size_1 < 600, f"1-of-1 envelope is {size_1} bytes — unexpectedly large"
