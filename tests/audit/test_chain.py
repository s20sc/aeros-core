"""aeros.audit.chain — cause_id chain verification (the AEROS design / HR-6).

Round-trip, tamper detection, depth-limit enforcement, missing-pubkey
rejection, and the HR-6 source-identity (trusted-keys) gate. Plus
reference-cycle and non-persona-leaf coverage so the verifier handles
the realistic episodic.db shape (most ``triggering_cause_ids`` will
reference non-persona rows).
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from aeros.audit.chain import (
    DEFAULT_MAX_CHAIN_DEPTH,
    SignedPersonaEvent,
    make_chain_verifier,
    verify_chain,
)
from aeros.audit.signer import AuditSigner
from aeros.marketplace.signing import Keypair
from aeros.runtime.persona_event import PersonaAdaptiveEvent

_NOW = datetime(2026, 5, 4, 12, 0, 0, tzinfo=UTC)


def _evt(
    *,
    capability: str = "manipulation.grasp",
    cause_ids: list[str] | None = None,
    magnitude: float = 0.1,
) -> PersonaAdaptiveEvent:
    return PersonaAdaptiveEvent(
        kind="skill_confidence_decrease",
        capability=capability,
        delta={"magnitude": magnitude},
        triggering_cause_ids=cause_ids or [],
        operator_signature=None,
        timestamp=_NOW,
    )


def _sign(signer: AuditSigner, event: PersonaAdaptiveEvent, cause_id: str) -> SignedPersonaEvent:
    sig = signer.sign(event)
    return SignedPersonaEvent(
        cause_id=cause_id,
        event=event,
        signature_hex=sig.signature_hex,
        signer_pubkey_hex=sig.signer_pubkey_hex,
    )


@pytest.fixture
def signer() -> AuditSigner:
    kp = Keypair.generate()
    return AuditSigner(
        private_key_bytes=kp.private_key_bytes,
        public_key_bytes=kp.public_key_bytes,
    )


@pytest.fixture
def trusted(signer: AuditSigner) -> frozenset[str]:
    """Trusted-keys set containing only the test signer's pubkey.

    Mirrors the production layout: a host's
    ``~/.aeros/trusted_keys/*.pub`` directory contributes the set the
    chain verifier consults. In unit tests we shortcut the directory
    walk and supply the set directly.
    """
    return frozenset({signer.public_key_hex})


# ------------------------------ round-trip ------------------------------ #


def test_verify_chain_single_event_roundtrip(signer: AuditSigner, trusted: frozenset[str]) -> None:
    head = _sign(signer, _evt(), "row-1")
    assert verify_chain(head, by_cause_id={"row-1": head}, trusted_pubkeys=trusted) is True


def test_verify_chain_two_link_roundtrip(signer: AuditSigner, trusted: frozenset[str]) -> None:
    parent = _sign(signer, _evt(capability="navigation.move_to"), "row-1")
    child = _sign(signer, _evt(cause_ids=["row-1"]), "row-2")
    by_id = {"row-1": parent, "row-2": child}
    assert verify_chain(child, by_cause_id=by_id, trusted_pubkeys=trusted) is True


def test_verify_chain_non_persona_leaf_terminates(
    signer: AuditSigner, trusted: frozenset[str]
) -> None:
    """Chain references that don't resolve to a persona row are leaves."""
    head = _sign(signer, _evt(cause_ids=["episodic-msg-42"]), "row-1")
    by_id = {"row-1": head}  # episodic-msg-42 is not in the index
    assert verify_chain(head, by_cause_id=by_id, trusted_pubkeys=trusted) is True


# ------------------------------ tampered chain ------------------------------ #


def test_verify_chain_rejects_tampered_head(signer: AuditSigner, trusted: frozenset[str]) -> None:
    head = _sign(signer, _evt(magnitude=0.1), "row-1")
    tampered_event = _evt(magnitude=0.4)
    tampered = SignedPersonaEvent(
        cause_id=head.cause_id,
        event=tampered_event,
        signature_hex=head.signature_hex,
        signer_pubkey_hex=head.signer_pubkey_hex,
    )
    assert verify_chain(tampered, by_cause_id={"row-1": tampered}, trusted_pubkeys=trusted) is False


def test_verify_chain_rejects_tampered_ancestor(
    signer: AuditSigner, trusted: frozenset[str]
) -> None:
    parent_real = _sign(signer, _evt(capability="manipulation.place"), "row-1")
    parent_tampered = SignedPersonaEvent(
        cause_id=parent_real.cause_id,
        event=_evt(capability="manipulation.place", magnitude=0.5),
        signature_hex=parent_real.signature_hex,
        signer_pubkey_hex=parent_real.signer_pubkey_hex,
    )
    child = _sign(signer, _evt(cause_ids=["row-1"]), "row-2")
    by_id = {"row-1": parent_tampered, "row-2": child}
    assert verify_chain(child, by_cause_id=by_id, trusted_pubkeys=trusted) is False


def test_verify_chain_rejects_tampered_signature(
    signer: AuditSigner, trusted: frozenset[str]
) -> None:
    head = _sign(signer, _evt(), "row-1")
    bad_sig = ("0" if head.signature_hex[0] != "0" else "1") + head.signature_hex[1:]
    bogus = SignedPersonaEvent(
        cause_id=head.cause_id,
        event=head.event,
        signature_hex=bad_sig,
        signer_pubkey_hex=head.signer_pubkey_hex,
    )
    assert verify_chain(bogus, by_cause_id={"row-1": bogus}, trusted_pubkeys=trusted) is False


# ------------------------------ depth limit ------------------------------ #


def test_verify_chain_accepts_chain_at_max_depth(
    signer: AuditSigner, trusted: frozenset[str]
) -> None:
    """A chain of exactly DEFAULT_MAX_CHAIN_DEPTH+1 envelopes verifies."""
    chain = []
    prev_cause: list[str] = []
    for i in range(DEFAULT_MAX_CHAIN_DEPTH + 1):
        ev = _evt(capability=f"cap-{i}", cause_ids=prev_cause)
        env = _sign(signer, ev, f"row-{i}")
        chain.append(env)
        prev_cause = [env.cause_id]
    by_id = {se.cause_id: se for se in chain}
    head = chain[-1]
    assert verify_chain(head, by_cause_id=by_id, trusted_pubkeys=trusted) is True


def test_verify_chain_rejects_chain_exceeding_max_depth(
    signer: AuditSigner, trusted: frozenset[str]
) -> None:
    chain = []
    prev_cause: list[str] = []
    for i in range(DEFAULT_MAX_CHAIN_DEPTH + 3):  # depth = 10 > 8
        ev = _evt(capability=f"cap-{i}", cause_ids=prev_cause)
        env = _sign(signer, ev, f"row-{i}")
        chain.append(env)
        prev_cause = [env.cause_id]
    by_id = {se.cause_id: se for se in chain}
    head = chain[-1]
    assert verify_chain(head, by_cause_id=by_id, trusted_pubkeys=trusted) is False


def test_verify_chain_respects_caller_max_depth(
    signer: AuditSigner, trusted: frozenset[str]
) -> None:
    parent = _sign(signer, _evt(capability="cap-0"), "row-0")
    child = _sign(signer, _evt(capability="cap-1", cause_ids=["row-0"]), "row-1")
    grand = _sign(signer, _evt(capability="cap-2", cause_ids=["row-1"]), "row-2")
    by_id = {se.cause_id: se for se in (parent, child, grand)}

    # max_depth=1 caps at one parent hop; the second hop blows the cap.
    assert verify_chain(grand, by_cause_id=by_id, trusted_pubkeys=trusted, max_depth=1) is False
    # max_depth=2 admits exactly the depth-2 chain.
    assert verify_chain(grand, by_cause_id=by_id, trusted_pubkeys=trusted, max_depth=2) is True


def test_verify_chain_rejects_negative_max_depth(
    signer: AuditSigner, trusted: frozenset[str]
) -> None:
    head = _sign(signer, _evt(), "row-1")
    with pytest.raises(ValueError):
        verify_chain(head, by_cause_id={"row-1": head}, trusted_pubkeys=trusted, max_depth=-1)


# ------------------------------ missing pubkey ------------------------------ #


def test_verify_chain_rejects_missing_pubkey_on_head(
    signer: AuditSigner, trusted: frozenset[str]
) -> None:
    head_real = _sign(signer, _evt(), "row-1")
    bogus = SignedPersonaEvent(
        cause_id=head_real.cause_id,
        event=head_real.event,
        signature_hex=head_real.signature_hex,
        signer_pubkey_hex="",  # missing
    )
    assert verify_chain(bogus, by_cause_id={"row-1": bogus}, trusted_pubkeys=trusted) is False


def test_verify_chain_rejects_short_pubkey_on_ancestor(
    signer: AuditSigner, trusted: frozenset[str]
) -> None:
    parent_real = _sign(signer, _evt(capability="cap-0"), "row-0")
    parent_no_pub = SignedPersonaEvent(
        cause_id=parent_real.cause_id,
        event=parent_real.event,
        signature_hex=parent_real.signature_hex,
        signer_pubkey_hex="00" * 16,  # 16 bytes, not 32 — Ed25519 invalid
    )
    child = _sign(signer, _evt(cause_ids=["row-0"]), "row-1")
    by_id = {"row-0": parent_no_pub, "row-1": child}
    assert verify_chain(child, by_cause_id=by_id, trusted_pubkeys=trusted) is False


def test_verify_chain_rejects_malformed_hex_pubkey(
    signer: AuditSigner, trusted: frozenset[str]
) -> None:
    head_real = _sign(signer, _evt(), "row-1")
    bogus = SignedPersonaEvent(
        cause_id=head_real.cause_id,
        event=head_real.event,
        signature_hex=head_real.signature_hex,
        signer_pubkey_hex="not-hex-at-all",
    )
    assert verify_chain(bogus, by_cause_id={"row-1": bogus}, trusted_pubkeys=trusted) is False


# ------------------------------ wrong key ------------------------------ #


def test_verify_chain_rejects_wrong_signer_on_head(
    signer: AuditSigner, trusted: frozenset[str]
) -> None:
    """Signature was made with one key but pubkey claims another."""
    other = AuditSigner(
        private_key_bytes=Keypair.generate().private_key_bytes,
        public_key_bytes=Keypair.generate().public_key_bytes,
    )
    head_real = _sign(signer, _evt(), "row-1")
    impostor = SignedPersonaEvent(
        cause_id=head_real.cause_id,
        event=head_real.event,
        signature_hex=head_real.signature_hex,
        signer_pubkey_hex=other.public_key_hex,
    )
    # Trust the impostor's pubkey too so the rejection isolates the
    # signature mismatch from the trust gate.
    trusted_with_impostor = trusted | {other.public_key_hex}
    assert (
        verify_chain(
            impostor, by_cause_id={"row-1": impostor}, trusted_pubkeys=trusted_with_impostor
        )
        is False
    )


# ------------------------------ HR-6 trusted-keys gate ------------------------------ #


def test_verify_chain_rejects_untrusted_signer_when_pubkey_not_in_set(
    signer: AuditSigner,
) -> None:
    """A syntactically valid signature from a key outside the trusted set is rejected.

    Without this gate, anyone with episodic.db write access could
    fabricate a fresh keypair, sign whatever adaptive delta they want,
    embed the pubkey, and the resolver would fold it as legitimate.
    HR-6 source-identity verification closes that hole.
    """
    head = _sign(signer, _evt(), "row-1")
    untrusted = frozenset()  # nothing trusted
    assert verify_chain(head, by_cause_id={"row-1": head}, trusted_pubkeys=untrusted) is False


def test_verify_chain_rejects_untrusted_signer_on_ancestor(
    signer: AuditSigner,
) -> None:
    """Trust check applies at every link — one untrusted parent rejects the head."""
    untrusted_kp = Keypair.generate()
    untrusted_signer = AuditSigner(
        private_key_bytes=untrusted_kp.private_key_bytes,
        public_key_bytes=untrusted_kp.public_key_bytes,
    )
    parent = _sign(untrusted_signer, _evt(capability="cap-0"), "row-0")
    child = _sign(signer, _evt(cause_ids=["row-0"]), "row-1")
    by_id = {"row-0": parent, "row-1": child}
    # Trust only the resident signer; the parent's pubkey is excluded.
    trusted = frozenset({signer.public_key_hex})
    assert verify_chain(child, by_cause_id=by_id, trusted_pubkeys=trusted) is False


def test_verify_chain_accepts_when_signer_in_trusted_set(
    signer: AuditSigner,
) -> None:
    """Positive counterpart: an explicitly trusted signer's chain folds normally."""
    head = _sign(signer, _evt(), "row-1")
    trusted = frozenset({signer.public_key_hex})
    assert verify_chain(head, by_cause_id={"row-1": head}, trusted_pubkeys=trusted) is True


def test_verify_chain_accepts_multi_signer_chain_when_all_trusted(
    signer: AuditSigner,
) -> None:
    """Multiple signers along the chain all need to be in the trusted set."""
    other_kp = Keypair.generate()
    other_signer = AuditSigner(
        private_key_bytes=other_kp.private_key_bytes,
        public_key_bytes=other_kp.public_key_bytes,
    )
    parent = _sign(other_signer, _evt(capability="cap-0"), "row-0")
    child = _sign(signer, _evt(cause_ids=["row-0"]), "row-1")
    by_id = {"row-0": parent, "row-1": child}
    trusted = frozenset({signer.public_key_hex, other_signer.public_key_hex})
    assert verify_chain(child, by_cause_id=by_id, trusted_pubkeys=trusted) is True


# ------------------------------ cycle handling ------------------------------ #


def test_verify_chain_handles_reference_cycle(signer: AuditSigner, trusted: frozenset[str]) -> None:
    """A cause_id that loops back terminates instead of infinite-recursing."""
    a = _sign(signer, _evt(capability="cap-a", cause_ids=["row-b"]), "row-a")
    b = _sign(signer, _evt(capability="cap-b", cause_ids=["row-a"]), "row-b")
    by_id = {"row-a": a, "row-b": b}
    assert verify_chain(a, by_cause_id=by_id, trusted_pubkeys=trusted) is True


# ------------------------------ make_chain_verifier ------------------------------ #


def test_make_chain_verifier_matches_resolver_shape(
    signer: AuditSigner, trusted: frozenset[str]
) -> None:
    """The factory returns a ``CauseChainVerifier``-compatible callable."""
    head = _sign(signer, _evt(), "row-1")
    verifier = make_chain_verifier([head], trusted_pubkeys=trusted)
    assert verifier(head.event) is True


def test_make_chain_verifier_rejects_unsigned_events(
    signer: AuditSigner, trusted: frozenset[str]
) -> None:
    """Events not in the signed list never fold (HR-6 fail-closed)."""
    head = _sign(signer, _evt(), "row-1")
    rogue_event = _evt(capability="rogue.skill")
    verifier = make_chain_verifier([head], trusted_pubkeys=trusted)
    assert verifier(rogue_event) is False


def test_make_chain_verifier_propagates_depth(signer: AuditSigner, trusted: frozenset[str]) -> None:
    parent = _sign(signer, _evt(capability="cap-0"), "row-0")
    child = _sign(signer, _evt(capability="cap-1", cause_ids=["row-0"]), "row-1")
    verifier_strict = make_chain_verifier([parent, child], trusted_pubkeys=trusted, max_depth=0)
    verifier_loose = make_chain_verifier([parent, child], trusted_pubkeys=trusted, max_depth=1)
    assert verifier_strict(child.event) is False
    assert verifier_loose(child.event) is True


def test_make_chain_verifier_propagates_trusted_set(signer: AuditSigner) -> None:
    """The verifier rejects untrusted signers even when the chain is otherwise valid."""
    head = _sign(signer, _evt(), "row-1")
    verifier = make_chain_verifier([head], trusted_pubkeys=frozenset())
    assert verifier(head.event) is False


# ------------------------------ resolver wiring ------------------------------ #


def test_resolver_signed_helper_folds_when_chain_verifies(
    signer: AuditSigner, trusted: frozenset[str]
) -> None:
    """``effective_persona_signed`` honours HR-6 via make_chain_verifier."""
    from aeros.runtime.persona_core import PersonaCore
    from aeros.runtime.persona_resolver import effective_persona_signed

    head = _sign(signer, _evt(magnitude=0.1, capability="manipulation.grasp"), "row-1")
    core = PersonaCore()
    profile = effective_persona_signed(core, [head], trusted_pubkeys=trusted)
    assert profile.adaptive.skill_confidence["manipulation.grasp"] == pytest.approx(0.9)


def test_resolver_signed_helper_rejects_tampered_event(
    signer: AuditSigner, trusted: frozenset[str]
) -> None:
    from aeros.runtime.persona_core import PersonaCore
    from aeros.runtime.persona_resolver import (
        ResolverRejection,
        effective_persona_signed,
    )

    head_real = _sign(signer, _evt(magnitude=0.1), "row-1")
    tampered_event = _evt(magnitude=0.4)
    head_tampered = SignedPersonaEvent(
        cause_id=head_real.cause_id,
        event=tampered_event,
        signature_hex=head_real.signature_hex,
        signer_pubkey_hex=head_real.signer_pubkey_hex,
    )
    core = PersonaCore()
    with pytest.raises(ResolverRejection):
        effective_persona_signed(core, [head_tampered], trusted_pubkeys=trusted)


def test_resolver_signed_helper_rejects_untrusted_signer(signer: AuditSigner) -> None:
    """``effective_persona_signed`` rejects rows whose signer is not trusted."""
    from aeros.runtime.persona_core import PersonaCore
    from aeros.runtime.persona_resolver import (
        ResolverRejection,
        effective_persona_signed,
    )

    head = _sign(signer, _evt(magnitude=0.1, capability="manipulation.grasp"), "row-1")
    core = PersonaCore()
    with pytest.raises(ResolverRejection):
        # Empty trusted set ⇒ even a self-consistently signed row is rejected.
        effective_persona_signed(core, [head], trusted_pubkeys=frozenset())
