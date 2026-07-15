"""Ed25519 signing primitives for ECM packages.

The marketplace's first piece of cryptographic infrastructure: an author
generates a keypair, signs an ``.aecm`` archive with it, and a bridge
operator verifies the signature against a directory of trusted public
keys before installing.

Format choices:

* **Algorithm.** Ed25519 — 32-byte private key, 32-byte public key,
  64-byte signature. Modern, fast, no nonce-reuse failure mode.
* **Serialization.** Private keys are PEM-encoded PKCS8 (no passphrase
  by default; the file's mode is 0600). Public keys are PEM-encoded
  SubjectPublicKeyInfo.
* **Detached signature.** A JSON file ``<pkg>.aecm.sig`` sits next to
  the ``.aecm`` archive carrying the SHA-256 of the archive bytes, a
  list of one or more signer entries (each with the signature, signer's
  public key, timestamp, and optional human name), and an optional
  ``quorum_policy`` hint (e.g. ``"2_of_3"``).
* **Trust resolution.** Verification compares each signer's public key
  bytes to the on-disk PEM files in a ``trusted_keys/`` directory. Any
  match accepts that signer. Untrusted signers contribute nothing to
  the quorum even if their crypto verifies. Quorum policy lives on the
  bridge (``bridge/configs/quorum_policy.yaml``) so a bridge operator
  can require ``k`` of ``n`` independent trusted signers regardless of
  what the envelope advertises.

V2 schema introduced 2026-05 for the multi-signer extension. V1
envelopes on disk continue to verify: ``from_json`` promotes them to a
1-of-1 v2 envelope at load time, and ``verify_aecm(..., quorum=1)`` (the
default) accepts them.

Out of scope: Sigstore / transparency log integration, revocation
lists, network registry publish / fetch, quota enforcement.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

SIG_SCHEMA_VERSION = "v2"
SIG_SCHEMA_VERSION_LEGACY = "v1"
SIG_ALGORITHM = "ed25519"
SIG_FILE_SUFFIX = ".sig"

_QUORUM_POLICY_RE = re.compile(r"^(?P<k>\d+)_of_(?P<n>\d+)$")


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class SigningError(Exception):
    """Base class for signing / verification failures."""


class KeyFormatError(SigningError):
    """Raised when a key file is unreadable or not Ed25519."""


class SignatureFileError(SigningError):
    """Raised when the .sig JSON is missing fields or malformed."""


class SignatureMismatchError(SigningError):
    """Raised when the cryptographic verify fails."""


class UntrustedKeyError(SigningError):
    """Raised when the signer's public key is not in the trust dir."""


class QuorumPolicyError(SigningError):
    """Raised when a quorum policy spec is malformed."""


# ---------------------------------------------------------------------------
# Keypair generation + serialization
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Keypair:
    """An Ed25519 keypair held in raw 32-byte form."""

    private_key_bytes: bytes
    public_key_bytes: bytes

    @classmethod
    def generate(cls) -> Keypair:
        priv = Ed25519PrivateKey.generate()
        priv_raw = priv.private_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PrivateFormat.Raw,
            encryption_algorithm=serialization.NoEncryption(),
        )
        pub_raw = priv.public_key().public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )
        return cls(private_key_bytes=priv_raw, public_key_bytes=pub_raw)

    @property
    def public_key_hex(self) -> str:
        return self.public_key_bytes.hex()

    def save(self, *, private_path: Path, public_path: Path | None = None) -> None:
        priv_obj = Ed25519PrivateKey.from_private_bytes(self.private_key_bytes)
        priv_pem = priv_obj.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )
        private_path.parent.mkdir(parents=True, exist_ok=True)
        private_path.write_bytes(priv_pem)
        os.chmod(private_path, stat.S_IRUSR | stat.S_IWUSR)

        if public_path is None:
            public_path = private_path.with_suffix(private_path.suffix + ".pub")
        pub_obj = priv_obj.public_key()
        pub_pem = pub_obj.public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        public_path.parent.mkdir(parents=True, exist_ok=True)
        public_path.write_bytes(pub_pem)


def load_private_key(path: Path) -> bytes:
    pem = path.read_bytes()
    try:
        priv = serialization.load_pem_private_key(pem, password=None)
    except (ValueError, TypeError) as exc:
        raise KeyFormatError(f"cannot parse private key {path}: {exc}") from exc
    if not isinstance(priv, Ed25519PrivateKey):
        raise KeyFormatError(f"key at {path} is not Ed25519 (got {type(priv).__name__})")
    return priv.private_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PrivateFormat.Raw,
        encryption_algorithm=serialization.NoEncryption(),
    )


def load_public_key(path: Path) -> bytes:
    pem = path.read_bytes()
    try:
        pub = serialization.load_pem_public_key(pem)
    except (ValueError, TypeError) as exc:
        raise KeyFormatError(f"cannot parse public key {path}: {exc}") from exc
    if not isinstance(pub, Ed25519PublicKey):
        raise KeyFormatError(f"key at {path} is not Ed25519 (got {type(pub).__name__})")
    return pub.public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )


# ---------------------------------------------------------------------------
# Sign / verify primitives
# ---------------------------------------------------------------------------


def compute_aecm_digest(aecm_path: Path) -> bytes:
    """Return the SHA-256 digest of an ``.aecm`` archive (raw 32 bytes)."""
    h = hashlib.sha256()
    with aecm_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.digest()


def sign_payload(private_key_bytes: bytes, payload: bytes) -> bytes:
    if len(private_key_bytes) != 32:
        raise KeyFormatError(f"Ed25519 private key must be 32 bytes (got {len(private_key_bytes)})")
    priv = Ed25519PrivateKey.from_private_bytes(private_key_bytes)
    return priv.sign(payload)


def verify_signature(public_key_bytes: bytes, payload: bytes, signature: bytes) -> bool:
    if len(public_key_bytes) != 32:
        raise KeyFormatError(f"Ed25519 public key must be 32 bytes (got {len(public_key_bytes)})")
    if len(signature) != 64:
        return False
    pub = Ed25519PublicKey.from_public_bytes(public_key_bytes)
    try:
        pub.verify(signature, payload)
    except InvalidSignature:
        return False
    return True


# ---------------------------------------------------------------------------
# Quorum policy
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QuorumPolicy:
    """Bridge-side ``k_of_n`` quorum requirement for ECM package signatures.

    ``k=1, n=1`` is the legacy single-signer posture. ``k=2, n=3`` means
    a verifying bridge will accept a package only if at least 2 distinct
    trusted signers have a cryptographically valid signature over the
    package digest; the envelope may carry up to ``n`` signatures.
    """

    k: int
    n: int

    def __post_init__(self) -> None:
        if self.k < 1 or self.n < 1:
            raise QuorumPolicyError(f"quorum policy {self.k}_of_{self.n}: k and n must be >= 1")
        if self.k > self.n:
            raise QuorumPolicyError(f"quorum policy {self.k}_of_{self.n}: k must be <= n")

    def as_spec(self) -> str:
        return f"{self.k}_of_{self.n}"

    @classmethod
    def parse(cls, spec: str) -> QuorumPolicy:
        match = _QUORUM_POLICY_RE.match(spec.strip())
        if not match:
            raise QuorumPolicyError(
                f"invalid quorum policy spec {spec!r}; expected 'k_of_n' (e.g. '2_of_3')"
            )
        return cls(k=int(match["k"]), n=int(match["n"]))

    @classmethod
    def single_signer(cls) -> QuorumPolicy:
        return cls(k=1, n=1)


def load_bridge_quorum_policy(path: Path) -> QuorumPolicy:
    """Read the bridge's quorum policy from a YAML or JSON file.

    Missing file -> 1-of-1 (legacy). Malformed file -> QuorumPolicyError.
    """
    if not path.is_file():
        return QuorumPolicy.single_signer()

    text = path.read_text(encoding="utf-8")
    data: object
    try:
        import yaml

        data = yaml.safe_load(text)
    except ImportError:
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise QuorumPolicyError(
                f"{path}: cannot parse (PyYAML unavailable, JSON fallback failed): {exc}"
            ) from exc
    except Exception as exc:  # pragma: no cover — defensive against yaml errors
        raise QuorumPolicyError(f"{path}: cannot parse policy file: {exc}") from exc

    if not isinstance(data, dict) or "quorum" not in data:
        raise QuorumPolicyError(f"{path}: missing top-level 'quorum' mapping")
    q = data["quorum"]
    if not isinstance(q, dict) or "k" not in q or "n" not in q:
        raise QuorumPolicyError(f"{path}: 'quorum' must define both 'k' and 'n'")
    try:
        return QuorumPolicy(k=int(q["k"]), n=int(q["n"]))
    except (TypeError, ValueError) as exc:
        raise QuorumPolicyError(f"{path}: k/n must be integers ({exc})") from exc


# ---------------------------------------------------------------------------
# .sig file: JSON envelope around (digest, list of signatures, metadata)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SignatureEntry:
    """One signer's contribution to a multi-signer envelope."""

    signature_hex: str
    signer_pubkey_hex: str
    signed_at: str
    signer_name: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "signature": self.signature_hex,
            "signer_pubkey": self.signer_pubkey_hex,
            "signed_at": self.signed_at,
            "signer_name": self.signer_name,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> SignatureEntry:
        for required in ("signature", "signer_pubkey", "signed_at"):
            if required not in data:
                raise SignatureFileError(f"signature entry missing required field {required!r}")
        return cls(
            signature_hex=str(data["signature"]),
            signer_pubkey_hex=str(data["signer_pubkey"]),
            signed_at=str(data["signed_at"]),
            signer_name=(str(data["signer_name"]) if data.get("signer_name") is not None else None),
        )


@dataclass(frozen=True)
class SignatureEnvelope:
    """Contents of an ``.aecm.sig`` file. JSON-serialisable.

    V2 (current) carries ``signatures: tuple[SignatureEntry, ...]`` plus
    an optional ``quorum_policy`` hint string (e.g. ``"2_of_3"``). A
    1-of-1 envelope is the canonical replacement for legacy v1
    single-signer envelopes.

    V1 envelopes on disk continue to verify: :meth:`from_json` promotes
    them to a 1-element ``signatures`` tuple with ``quorum_policy=None``.
    """

    schema_version: str
    algorithm: str
    aecm_sha256_hex: str
    signatures: tuple[SignatureEntry, ...]
    quorum_policy: str | None = None

    @property
    def primary_signature(self) -> SignatureEntry | None:
        return self.signatures[0] if self.signatures else None

    @property
    def signature_hex(self) -> str:
        return self.signatures[0].signature_hex if self.signatures else ""

    @property
    def signer_pubkey_hex(self) -> str:
        return self.signatures[0].signer_pubkey_hex if self.signatures else ""

    @property
    def signed_at(self) -> str:
        return self.signatures[0].signed_at if self.signatures else ""

    @property
    def signer_name(self) -> str | None:
        return self.signatures[0].signer_name if self.signatures else None

    @classmethod
    def single_signer(
        cls,
        *,
        aecm_sha256_hex: str,
        signature_hex: str,
        signer_pubkey_hex: str,
        signed_at: str,
        signer_name: str | None = None,
        quorum_policy: str | None = None,
    ) -> SignatureEnvelope:
        entry = SignatureEntry(
            signature_hex=signature_hex,
            signer_pubkey_hex=signer_pubkey_hex,
            signed_at=signed_at,
            signer_name=signer_name,
        )
        return cls(
            schema_version=SIG_SCHEMA_VERSION,
            algorithm=SIG_ALGORITHM,
            aecm_sha256_hex=aecm_sha256_hex,
            signatures=(entry,),
            quorum_policy=quorum_policy,
        )

    def with_appended(self, entry: SignatureEntry) -> SignatureEnvelope:
        new_sigs = tuple(
            s for s in self.signatures if s.signer_pubkey_hex != entry.signer_pubkey_hex
        )
        return SignatureEnvelope(
            schema_version=SIG_SCHEMA_VERSION,
            algorithm=self.algorithm,
            aecm_sha256_hex=self.aecm_sha256_hex,
            signatures=(*new_sigs, entry),
            quorum_policy=self.quorum_policy,
        )

    def with_quorum_policy(self, policy: str | QuorumPolicy | None) -> SignatureEnvelope:
        if isinstance(policy, QuorumPolicy):
            spec: str | None = policy.as_spec()
        else:
            spec = policy
        if spec is not None:
            QuorumPolicy.parse(spec)
        return SignatureEnvelope(
            schema_version=SIG_SCHEMA_VERSION,
            algorithm=self.algorithm,
            aecm_sha256_hex=self.aecm_sha256_hex,
            signatures=self.signatures,
            quorum_policy=spec,
        )

    def to_json(self) -> str:
        return json.dumps(
            {
                "schema_version": self.schema_version,
                "algorithm": self.algorithm,
                "aecm_sha256": self.aecm_sha256_hex,
                "signatures": [entry.to_dict() for entry in self.signatures],
                "quorum_policy": self.quorum_policy,
            },
            indent=2,
            sort_keys=True,
        )

    @classmethod
    def from_json(cls, text: str) -> SignatureEnvelope:
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise SignatureFileError(f"signature file is not valid JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise SignatureFileError("signature file top-level must be a JSON object")
        for required in ("schema_version", "algorithm", "aecm_sha256"):
            if required not in data:
                raise SignatureFileError(f"signature file missing required field {required!r}")
        schema = data["schema_version"]
        if schema not in (SIG_SCHEMA_VERSION, SIG_SCHEMA_VERSION_LEGACY):
            raise SignatureFileError(
                f"unsupported signature schema_version {schema!r}; this build"
                f" understands {SIG_SCHEMA_VERSION_LEGACY!r} (legacy) and"
                f" {SIG_SCHEMA_VERSION!r} (current)"
            )
        if data["algorithm"] != SIG_ALGORITHM:
            raise SignatureFileError(
                f"unsupported signature algorithm {data['algorithm']!r};"
                f" this build understands {SIG_ALGORITHM!r}"
            )

        if schema == SIG_SCHEMA_VERSION_LEGACY:
            for required in ("signature", "signer_pubkey", "signed_at"):
                if required not in data:
                    raise SignatureFileError(
                        f"v1 signature file missing required field {required!r}"
                    )
            entry = SignatureEntry(
                signature_hex=str(data["signature"]),
                signer_pubkey_hex=str(data["signer_pubkey"]),
                signed_at=str(data["signed_at"]),
                signer_name=(
                    str(data["signer_name"]) if data.get("signer_name") is not None else None
                ),
            )
            return cls(
                schema_version=SIG_SCHEMA_VERSION_LEGACY,
                algorithm=str(data["algorithm"]),
                aecm_sha256_hex=str(data["aecm_sha256"]),
                signatures=(entry,),
                quorum_policy=None,
            )

        sigs_raw = data.get("signatures")
        if not isinstance(sigs_raw, list) or not sigs_raw:
            raise SignatureFileError("v2 signature file missing non-empty 'signatures' list")
        entries = tuple(SignatureEntry.from_dict(s) for s in sigs_raw)
        quorum_policy = data.get("quorum_policy")
        if quorum_policy is not None and not isinstance(quorum_policy, str):
            raise SignatureFileError(
                f"v2 quorum_policy must be a string, got {type(quorum_policy).__name__}"
            )
        return cls(
            schema_version=SIG_SCHEMA_VERSION,
            algorithm=str(data["algorithm"]),
            aecm_sha256_hex=str(data["aecm_sha256"]),
            signatures=entries,
            quorum_policy=quorum_policy,
        )


def sign_aecm(
    aecm_path: Path,
    *,
    private_key_bytes: bytes,
    public_key_bytes: bytes,
    signer_name: str | None = None,
    sig_path: Path | None = None,
    append: bool = False,
    quorum_policy: str | QuorumPolicy | None = None,
) -> Path:
    """Sign an ``.aecm`` archive; return the path to the written ``.sig`` file.

    When ``append=True`` and the target ``.sig`` already exists with a
    matching archive digest, the new signature is added to the existing
    envelope. When ``append=False`` (default) the envelope is rewritten
    with this signer as the sole entry.

    Pass ``quorum_policy`` (a ``"k_of_n"`` string or a
    :class:`QuorumPolicy`) to record an advisory verifying posture hint
    on the envelope. Bridges enforce their own
    ``bridge/configs/quorum_policy.yaml``.
    """
    digest = compute_aecm_digest(aecm_path)
    signature = sign_payload(private_key_bytes, digest)
    entry = SignatureEntry(
        signature_hex=signature.hex(),
        signer_pubkey_hex=public_key_bytes.hex(),
        signed_at=datetime.now(UTC).isoformat(),
        signer_name=signer_name,
    )

    target = sig_path or aecm_path.with_suffix(aecm_path.suffix + SIG_FILE_SUFFIX)

    base: SignatureEnvelope | None = None
    if append and target.is_file():
        try:
            base = SignatureEnvelope.from_json(target.read_text(encoding="utf-8"))
        except SignatureFileError:
            base = None
        if base is not None and base.aecm_sha256_hex != digest.hex():
            raise SignatureFileError(
                f"refusing to append signature onto {target}: archive digest changed"
                " since the prior envelope was written"
            )

    if base is None:
        envelope = SignatureEnvelope(
            schema_version=SIG_SCHEMA_VERSION,
            algorithm=SIG_ALGORITHM,
            aecm_sha256_hex=digest.hex(),
            signatures=(entry,),
            quorum_policy=None,
        )
    else:
        envelope = base.with_appended(entry)

    if quorum_policy is not None:
        envelope = envelope.with_quorum_policy(quorum_policy)

    target.write_text(envelope.to_json(), encoding="utf-8")
    return target


def finalize_quorum_policy(sig_path: Path, *, policy: str | QuorumPolicy) -> Path:
    """Stamp a ``quorum_policy`` hint onto an existing ``.sig`` file."""
    envelope = SignatureEnvelope.from_json(sig_path.read_text(encoding="utf-8"))
    envelope = envelope.with_quorum_policy(policy)
    sig_path.write_text(envelope.to_json(), encoding="utf-8")
    return sig_path


# ---------------------------------------------------------------------------
# Verification + trust resolution
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VerifiedSigner:
    """Per-signer outcome of a multi-signer verify pass."""

    signer_pubkey_hex: str
    signer_name: str | None
    signed_at: str | None
    crypto_valid: bool
    trusted: bool
    matched_trusted_key_path: Path | None = None
    error: str | None = None


@dataclass(frozen=True)
class VerifyResult:
    """Outcome of a verify call across one or more signers.

    Top-level summary fields preserve single-signer ergonomics for
    callers that haven't been updated for quorum awareness — they
    reflect the primary (first) signer's outcome.
    """

    valid: bool
    signer_pubkey_hex: str
    matched_trusted_key_path: Path | None = None
    trusted: bool = False
    digest_hex: str = ""
    error: str | None = None
    signer_name: str | None = None
    signed_at: str | None = None
    notes: list[str] = field(default_factory=list)
    signers: tuple[VerifiedSigner, ...] = ()
    crypto_valid_count: int = 0
    trusted_count: int = 0
    quorum_required: int = 1
    quorum_policy: str | None = None


def _load_trusted_keys(trusted_dir: Path) -> dict[str, Path]:
    if not trusted_dir.is_dir():
        return {}
    out: dict[str, Path] = {}
    for path in sorted(trusted_dir.glob("*.pub")):
        try:
            raw = load_public_key(path)
        except KeyFormatError:
            continue
        out[raw.hex()] = path
    return out


def verify_aecm(
    aecm_path: Path,
    *,
    sig_path: Path | None = None,
    trusted_keys_dir: Path | None = None,
    quorum: int = 1,
) -> VerifyResult:
    """Verify the detached signature on *aecm_path*.

    The ``quorum`` parameter (default ``1``) is the number of
    cryptographically-valid trusted signers required for the bridge to
    accept the package.
    """
    if quorum < 1:
        raise QuorumPolicyError(f"quorum must be >= 1 (got {quorum})")

    sig_target = sig_path or aecm_path.with_suffix(aecm_path.suffix + SIG_FILE_SUFFIX)
    if not sig_target.is_file():
        return VerifyResult(
            valid=False,
            signer_pubkey_hex="",
            error=f"signature file not found: {sig_target}",
            quorum_required=quorum,
        )
    try:
        envelope = SignatureEnvelope.from_json(sig_target.read_text(encoding="utf-8"))
    except SignatureFileError as exc:
        return VerifyResult(
            valid=False,
            signer_pubkey_hex="",
            error=str(exc),
            quorum_required=quorum,
        )

    digest = compute_aecm_digest(aecm_path)
    primary = envelope.primary_signature
    primary_pubkey = primary.signer_pubkey_hex if primary else ""
    primary_name = primary.signer_name if primary else None
    primary_signed_at = primary.signed_at if primary else None

    if digest.hex() != envelope.aecm_sha256_hex:
        return VerifyResult(
            valid=False,
            signer_pubkey_hex=primary_pubkey,
            digest_hex=digest.hex(),
            signer_name=primary_name,
            signed_at=primary_signed_at,
            error=(
                "aecm digest mismatch: archive content has changed since signing"
                f" (expected {envelope.aecm_sha256_hex}, got {digest.hex()})"
            ),
            quorum_required=quorum,
            quorum_policy=envelope.quorum_policy,
        )

    trusted_map: dict[str, Path] = {}
    notes: list[str] = []
    if trusted_keys_dir is not None:
        trusted_map = _load_trusted_keys(trusted_keys_dir)
        if not trusted_map:
            notes.append(f"trusted_keys directory has no usable PEMs: {trusted_keys_dir}")

    signer_results: list[VerifiedSigner] = []
    crypto_valid = 0
    trusted_valid_pubkeys: set[str] = set()
    first_crypto_error: str | None = None

    for entry in envelope.signatures:
        per_signer_error: str | None = None
        try:
            pubkey_bytes = bytes.fromhex(entry.signer_pubkey_hex)
            signature = bytes.fromhex(entry.signature_hex)
        except ValueError as exc:
            per_signer_error = f"hex decode failed: {exc}"
            ok = False
        else:
            try:
                ok = verify_signature(pubkey_bytes, digest, signature)
            except KeyFormatError as exc:
                per_signer_error = str(exc)
                ok = False
            if not ok and per_signer_error is None:
                per_signer_error = "cryptographic signature does not verify against signer pubkey"

        matched = trusted_map.get(entry.signer_pubkey_hex) if trusted_keys_dir is not None else None
        trusted_for_entry = matched is not None and ok

        if ok:
            crypto_valid += 1
            if trusted_for_entry:
                trusted_valid_pubkeys.add(entry.signer_pubkey_hex)
        elif first_crypto_error is None:
            first_crypto_error = per_signer_error

        signer_results.append(
            VerifiedSigner(
                signer_pubkey_hex=entry.signer_pubkey_hex,
                signer_name=entry.signer_name,
                signed_at=entry.signed_at,
                crypto_valid=ok,
                trusted=trusted_for_entry,
                matched_trusted_key_path=matched,
                error=per_signer_error,
            )
        )

    trusted_count = len(trusted_valid_pubkeys)
    crypto_ok = crypto_valid >= quorum
    quorum_trusted_ok = trusted_count >= quorum and trusted_keys_dir is not None

    primary_match: Path | None = None
    if trusted_keys_dir is not None and primary:
        primary_match = trusted_map.get(primary.signer_pubkey_hex)

    error: str | None = None
    if not crypto_ok:
        if quorum == 1 and first_crypto_error and len(envelope.signatures) == 1:
            error = first_crypto_error
        else:
            error = (
                f"quorum not met: {crypto_valid} of {len(envelope.signatures)} "
                f"signatures verified cryptographically; required quorum={quorum}"
            )

    return VerifyResult(
        valid=crypto_ok,
        signer_pubkey_hex=primary_pubkey,
        matched_trusted_key_path=primary_match,
        trusted=quorum_trusted_ok,
        digest_hex=digest.hex(),
        error=error,
        signer_name=primary_name,
        signed_at=primary_signed_at,
        notes=notes,
        signers=tuple(signer_results),
        crypto_valid_count=crypto_valid,
        trusted_count=trusted_count,
        quorum_required=quorum,
        quorum_policy=envelope.quorum_policy,
    )
