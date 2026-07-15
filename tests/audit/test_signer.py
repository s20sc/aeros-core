"""aeros.audit.signer — Ed25519 sign / verify for PersonaAdaptiveEvent.

The AEROS design makes signing mandatory for every persona_adaptation
row. This module exercises the round-trip property (sign + verify ==
True), every supported tamper mode (== False), and the canonical
payload determinism (same event bytes across calls and process
reincarnations of the model).
"""

from __future__ import annotations

import dataclasses
from datetime import UTC, datetime
from pathlib import Path

import pytest

from aeros.audit.signer import (
    AuditSigner,
    canonical_event_payload,
    compute_event_digest,
    key_fingerprint,
    load_resident_signer,
    sign_event,
    verify_event,
)
from aeros.marketplace.signing import KeyFormatError, Keypair
from aeros.runtime.persona_event import PersonaAdaptiveEvent

_NOW = datetime(2026, 5, 4, 12, 0, 0, tzinfo=UTC)


def _evt(**kwargs: object) -> PersonaAdaptiveEvent:
    base: dict[str, object] = {
        "kind": "skill_confidence_decrease",
        "capability": "manipulation.grasp",
        "delta": {"magnitude": 0.1},
        "triggering_cause_ids": ["cause-1"],
        "operator_signature": None,
        "timestamp": _NOW,
    }
    base.update(kwargs)
    return PersonaAdaptiveEvent(**base)  # type: ignore[arg-type]


@pytest.fixture
def signer() -> AuditSigner:
    kp = Keypair.generate()
    return AuditSigner(
        private_key_bytes=kp.private_key_bytes,
        public_key_bytes=kp.public_key_bytes,
    )


def test_canonical_payload_is_deterministic() -> None:
    e1 = _evt(delta={"magnitude": 0.1})
    e2 = _evt(delta={"magnitude": 0.1})
    assert canonical_event_payload(e1) == canonical_event_payload(e2)


def test_canonical_payload_excludes_operator_signature() -> None:
    """Per the AEROS design, the operator signature is attached AFTER signing the surface."""
    e_unsigned = _evt(operator_signature=None, kind="skill_confidence_increase")
    e_signed = _evt(operator_signature="sig:test", kind="skill_confidence_increase")
    assert canonical_event_payload(e_unsigned) == canonical_event_payload(e_signed)


def test_sign_then_verify_roundtrip(signer: AuditSigner) -> None:
    event = _evt()
    sig = signer.sign(event)
    assert verify_event(
        event,
        signature_hex=sig.signature_hex,
        signer_pubkey_hex=sig.signer_pubkey_hex,
    )


def test_verify_rejects_tampered_kind(signer: AuditSigner) -> None:
    event = _evt()
    sig = signer.sign(event)
    tampered = _evt(
        kind="drift_event",
        capability=None,
        delta={"severity": "high", "reason": "x"},
    )
    assert not verify_event(
        tampered,
        signature_hex=sig.signature_hex,
        signer_pubkey_hex=sig.signer_pubkey_hex,
    )


def test_verify_rejects_tampered_delta(signer: AuditSigner) -> None:
    event = _evt(delta={"magnitude": 0.1})
    sig = signer.sign(event)
    tampered = _evt(delta={"magnitude": 0.2})
    assert not verify_event(
        tampered,
        signature_hex=sig.signature_hex,
        signer_pubkey_hex=sig.signer_pubkey_hex,
    )


def test_verify_rejects_tampered_signature(signer: AuditSigner) -> None:
    event = _evt()
    sig = signer.sign(event)
    # Flip one nibble.
    bad_hex = ("0" if sig.signature_hex[0] != "0" else "1") + sig.signature_hex[1:]
    assert not verify_event(
        event,
        signature_hex=bad_hex,
        signer_pubkey_hex=sig.signer_pubkey_hex,
    )


def test_verify_rejects_wrong_public_key(signer: AuditSigner) -> None:
    event = _evt()
    sig = signer.sign(event)
    other = AuditSigner(
        private_key_bytes=Keypair.generate().private_key_bytes,
        public_key_bytes=Keypair.generate().public_key_bytes,
    )
    assert not verify_event(
        event,
        signature_hex=sig.signature_hex,
        signer_pubkey_hex=other.public_key_hex,
    )


def test_verify_rejects_malformed_hex(signer: AuditSigner) -> None:
    event = _evt()
    assert not verify_event(
        event,
        signature_hex="not-hex",
        signer_pubkey_hex=signer.public_key_hex,
    )
    assert not verify_event(
        event,
        signature_hex="abcd",
        signer_pubkey_hex="not-hex",
    )


def test_verify_rejects_short_pubkey(signer: AuditSigner) -> None:
    event = _evt()
    sig = signer.sign(event)
    assert not verify_event(
        event,
        signature_hex=sig.signature_hex,
        signer_pubkey_hex="00" * 16,  # 16 bytes, not 32
    )


def test_signature_envelope_has_fingerprint(signer: AuditSigner) -> None:
    event = _evt()
    sig = signer.sign(event)
    assert sig.fingerprint == key_fingerprint(signer.public_key_bytes)
    assert len(sig.fingerprint) == 16
    assert all(c in "0123456789abcdef" for c in sig.fingerprint)


def test_compute_event_digest_returns_32_bytes() -> None:
    digest = compute_event_digest(_evt())
    assert isinstance(digest, bytes)
    assert len(digest) == 32


def test_module_level_sign_event_helper_matches_method(signer: AuditSigner) -> None:
    event = _evt()
    via_method = signer.sign(event)
    via_helper = sign_event(
        event,
        private_key_bytes=signer.private_key_bytes,
        public_key_bytes=signer.public_key_bytes,
    )
    assert via_helper.signature_hex == via_method.signature_hex
    assert via_helper.signer_pubkey_hex == via_method.signer_pubkey_hex


def test_audit_signer_rejects_wrong_key_size() -> None:
    with pytest.raises(KeyFormatError):
        AuditSigner(private_key_bytes=b"\x00" * 16, public_key_bytes=b"\x00" * 32)
    with pytest.raises(KeyFormatError):
        AuditSigner(private_key_bytes=b"\x00" * 32, public_key_bytes=b"\x00" * 16)


def test_load_resident_signer_round_trip(tmp_path: Path) -> None:
    """Resident key file loads back into a working AuditSigner."""
    kp = Keypair.generate()
    private_path = tmp_path / "resident_signing.key"
    kp.save(private_path=private_path)
    signer = load_resident_signer(private_path)
    assert signer.private_key_bytes == kp.private_key_bytes
    assert signer.public_key_bytes == kp.public_key_bytes
    event = _evt()
    sig = signer.sign(event)
    assert verify_event(
        event,
        signature_hex=sig.signature_hex,
        signer_pubkey_hex=sig.signer_pubkey_hex,
    )


def test_canonical_payload_changes_with_applied_flag() -> None:
    """HR-2: applied=False rows must be distinguishable in the signed surface."""
    e_applied = _evt(applied=True)
    e_skipped = _evt(applied=False)
    assert canonical_event_payload(e_applied) != canonical_event_payload(e_skipped)


def test_dataclass_signer_is_frozen(signer: AuditSigner) -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        signer.private_key_bytes = b"\x00" * 32  # type: ignore[misc]
