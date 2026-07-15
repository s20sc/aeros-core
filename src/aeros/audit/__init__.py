"""Audit infrastructure: signing primitives for cause_id chain entries.

The AEROS design makes cause_id chain signing mandatory from the first
``persona_adaptation`` row. The signer surface lives here (rather than
under ``aeros.runtime.*``) so non-runtime call sites — operator CLIs,
Layer 3 export validators — can sign / verify without importing the
resolver or the persona model.

``signer`` ships ``AuditSigner`` + ``sign_event`` / ``verify_event``.
``trusted_keys`` lifts trusted-keys infra (``load_trusted_pubkeys``,
``ensure_resident_keypair``) out of ``aeros.cli.migrate`` so the
resolver and operator CLIs share the migrate CLI's PEM-walk logic;
``chain`` adds the ``triggering_cause_ids`` chain verifier
(``SignedPersonaEvent`` + ``verify_chain``) the resolver wires into
the HR-6 ``CauseChainVerifier`` hook.
"""

from __future__ import annotations

from aeros.audit.chain import (
    DEFAULT_MAX_CHAIN_DEPTH,
    SignedPersonaEvent,
    make_chain_verifier,
    verify_chain,
)
from aeros.audit.signer import (
    AuditSigner,
    EventSignature,
    canonical_event_payload,
    compute_event_digest,
    key_fingerprint,
    load_resident_signer,
    sign_event,
    verify_event,
)
from aeros.audit.trusted_keys import (
    DEFAULT_RESIDENT_KEY_PATH,
    DEFAULT_TRUSTED_KEYS_DIR,
    ensure_resident_keypair,
    is_trusted_pubkey,
    load_trusted_pubkeys,
)

__all__ = [
    "AuditSigner",
    "DEFAULT_MAX_CHAIN_DEPTH",
    "DEFAULT_RESIDENT_KEY_PATH",
    "DEFAULT_TRUSTED_KEYS_DIR",
    "EventSignature",
    "SignedPersonaEvent",
    "canonical_event_payload",
    "compute_event_digest",
    "ensure_resident_keypair",
    "is_trusted_pubkey",
    "key_fingerprint",
    "load_resident_signer",
    "load_trusted_pubkeys",
    "make_chain_verifier",
    "sign_event",
    "verify_chain",
    "verify_event",
]
