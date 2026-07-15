"""`aeros ecm` CLI — package / install / uninstall / list / inspect ECM contracts.

Turns ECM development from "edit Python by hand and restart the
bridge" into a tooled workflow. Customers, partners, and forks need a
predictable way to ship a new capability.

Workflow

    Author an ECM directory:
        my_ecm/
        ├── manifest.json     # the 6-dim contract manifest
        └── ecm.py            # Python implementation (optional)

    aeros ecm package ./my_ecm                  # → my_ecm-1.0.0.aecm
    aeros ecm install ./my_ecm-1.0.0.aecm       # extracts into bridge/
    aeros ecm uninstall manipulation.my_ecm     # removes installed files

    # restart bridge — identity_hash flips because ecm_registry_hash changed
    make bridge-down && make bridge-up

    aeros ecm list                              # confirm registration
    aeros ecm inspect manipulation.fold_and_pinch

Code-level registration in bridge/app/main.py is left to the operator;
auto-rewriting bridge code is too risky to do silently. The install
command prints the exact snippet to add.
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import shutil
import sys
import zipfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

# .aecm is the package extension — distinct from .whl / .zip so end users
# can't accidentally mistake an ECM for a Python wheel.
ECM_PACKAGE_EXT = ".aecm"

# Default install target — the bridge config layout the runtime reads from.
_DEFAULT_BRIDGE_ROOT = Path(__file__).resolve().parents[3] / "bridge"
_DEFAULT_CONTRACTS_DIR = _DEFAULT_BRIDGE_ROOT / "configs" / "contracts"
_DEFAULT_ECM_PY_DIR = _DEFAULT_BRIDGE_ROOT / "app" / "ecm"
_DEFAULT_BRIDGE_MAIN = _DEFAULT_BRIDGE_ROOT / "app" / "main.py"


# --------------------- shared helpers --------------------- #


def _read_manifest(manifest_path: Path) -> dict[str, Any]:
    """Load + minimally validate an ECM manifest.json."""
    if not manifest_path.exists():
        raise FileNotFoundError(f"manifest.json not found at {manifest_path}")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{manifest_path}: top-level must be an object")
    for required in ("capability", "ecm_name", "contract_version"):
        if required not in data or not isinstance(data[required], str):
            raise ValueError(f"{manifest_path}: missing required field '{required}'")
    return data


def _slug(text: str) -> str:
    """Convert a capability name into a filename-safe slug."""
    return text.replace(".", "_").replace("/", "_").replace(" ", "_")


def _relative_or_abs(p: Path) -> str:
    """Render a path relative to the repo root if possible, else absolute.

    Used in user-facing output so the common case ('installed to
    bridge/configs/contracts/...') is short while overrides outside the
    repo (e.g. tmp_path in tests) still print sensibly.
    """
    try:
        return str(p.relative_to(_DEFAULT_BRIDGE_ROOT.parent))
    except ValueError:
        return str(p)


# --------------------- package --------------------- #


def cmd_package(args: argparse.Namespace) -> int:
    """Zip an ECM directory into a .aecm archive."""
    src = Path(args.source).expanduser().resolve()
    if not src.is_dir():
        print(f"error: source must be a directory, got {src}", file=sys.stderr)
        return 2

    manifest_path = src / "manifest.json"
    try:
        manifest = _read_manifest(manifest_path)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    capability = manifest["capability"]
    version = manifest["contract_version"]

    out_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else Path.cwd()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{_slug(capability)}-{version}{ECM_PACKAGE_EXT}"

    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", json.dumps(manifest, indent=2, sort_keys=True))
        # Bundle every other file in the source directory verbatim.
        for path in src.rglob("*"):
            if path.is_dir() or path.name == "manifest.json":
                continue
            arcname = path.relative_to(src).as_posix()
            zf.write(path, arcname)

    print(f"packaged: {out_path}")
    print(f"  capability: {capability}")
    print(f"  version:    {version}")
    return 0


# --------------------- install --------------------- #


_DEFAULT_QUORUM_POLICY_PATH = _DEFAULT_BRIDGE_ROOT / "configs" / "quorum_policy.yaml"


def _enforce_signature(
    pkg: Path,
    *,
    allow_unsigned: bool,
    trusted_keys_dir: Path,
    sig_path: Path | None,
    quorum_policy_path: Path | None = None,
) -> int:
    """Run the install-time signature gate. Returns 0 on accept, non-zero on reject.

    Migration posture (initial rollout):
    * Default — unsigned and untrusted-but-valid packages get a printed
      warning, install continues. Tampered or cryptographically invalid
      signatures always reject (return non-zero).
    * ``AEROS_REQUIRE_SIGNED_ECM=1`` — strict mode. Unsigned and
      untrusted packages also reject. Tampered signatures still reject.
    * ``--allow-unsigned`` — one-off escape hatch. Skips the check
      entirely with a printed warning regardless of env mode.

    A bridge-side ``k_of_n`` quorum policy is loaded from
    ``bridge/configs/quorum_policy.yaml`` (override with
    ``quorum_policy_path``). The default 1-of-1 file ships at repo head
    and preserves single-signer behaviour; raising ``k`` requires
    multiple distinct trusted signers per package.
    """
    from aeros.marketplace.signing import (
        QuorumPolicyError,
        load_bridge_quorum_policy,
        verify_aecm,
    )

    require_signed = os.environ.get("AEROS_REQUIRE_SIGNED_ECM", "").lower() in {
        "1",
        "true",
        "yes",
    }

    if allow_unsigned:
        print(
            "  ⚠ --allow-unsigned: skipping signature check (operator-acknowledged install)",
            file=sys.stderr,
        )
        return 0

    policy_path = (
        quorum_policy_path if quorum_policy_path is not None else _DEFAULT_QUORUM_POLICY_PATH
    )
    try:
        bridge_policy = load_bridge_quorum_policy(policy_path)
    except QuorumPolicyError as exc:
        print(
            f"error: bridge quorum policy at {policy_path} is malformed: {exc}",
            file=sys.stderr,
        )
        return 3

    result = verify_aecm(
        pkg,
        sig_path=sig_path,
        trusted_keys_dir=trusted_keys_dir,
        quorum=bridge_policy.k,
    )

    if result.error and "signature file not found" in result.error:
        if require_signed:
            print(
                f"error: package {pkg.name} is unsigned and "
                f"AEROS_REQUIRE_SIGNED_ECM=1; refusing to install. "
                f"Run `aeros ecm sign {pkg.name} --key <NAME>` first, "
                f"or pass --allow-unsigned for a one-off bypass.",
                file=sys.stderr,
            )
            return 3
        print(
            f"  ⚠ {pkg.name} is unsigned. Install continuing (legacy mode); "
            f"set AEROS_REQUIRE_SIGNED_ECM=1 to enforce.",
            file=sys.stderr,
        )
        return 0

    if not result.valid:
        # Tampered archive or malformed sig — always reject regardless of env.
        print(
            f"error: signature check FAILED for {pkg.name}: {result.error}",
            file=sys.stderr,
        )
        return 3

    if not result.trusted:
        quorum_suffix = (
            f" (quorum requires {bridge_policy.k} of {bridge_policy.n}; "
            f"{result.trusted_count} trusted signer(s) verified)"
            if bridge_policy.k > 1
            else ""
        )
        if require_signed:
            if bridge_policy.k > 1:
                print(
                    f"error: package {pkg.name} does not satisfy bridge quorum "
                    f"policy{quorum_suffix}; refusing to install. Have publishers "
                    f"co-sign with `aeros ecm sign <PKG> --key <NAME> --append` "
                    f"and ensure their public keys are in {trusted_keys_dir}.",
                    file=sys.stderr,
                )
            else:
                print(
                    f"error: signer {result.signer_pubkey_hex} is not in the trusted "
                    f"keys directory ({trusted_keys_dir}); refusing to install. "
                    f"Add their .pub there or pass --allow-unsigned.",
                    file=sys.stderr,
                )
            return 3
        print(
            f"  ⚠ package {pkg.name} does not meet quorum{quorum_suffix or ''} "
            f"(no matching .pub in {trusted_keys_dir}). Install continuing "
            f"(legacy mode); set AEROS_REQUIRE_SIGNED_ECM=1 to enforce.",
            file=sys.stderr,
        )
        return 0

    if bridge_policy.k > 1:
        signer_blurb = ", ".join(
            f"{s.signer_name or '(unnamed)'}({s.signer_pubkey_hex[:8]}…)"
            for s in result.signers
            if s.trusted
        )
        print(
            f"  ✓ quorum met: {result.trusted_count} trusted signer(s) "
            f"[{bridge_policy.as_spec()}]: {signer_blurb}"
        )
    else:
        print(
            f"  ✓ signature trusted: {result.signer_name or '(unnamed)'} "
            f"({result.signer_pubkey_hex[:16]}…)"
        )
    return 0


def cmd_install(args: argparse.Namespace) -> int:
    """Unpack an .aecm archive into a bridge config layout."""
    pkg = Path(args.package).expanduser().resolve()
    if not pkg.is_file():
        print(f"error: package not found: {pkg}", file=sys.stderr)
        return 2

    # Accept Namespaces that omit the gate args (older test fixtures pre-date
    # the signature gate). Defaults: warn-but-continue (legacy posture).
    trusted_keys_dir_arg = getattr(args, "trusted_keys_dir", None)
    sig_path_arg = getattr(args, "sig_path", None)
    allow_unsigned = bool(getattr(args, "allow_unsigned", False))

    trusted_keys_dir = (
        Path(trusted_keys_dir_arg or _DEFAULT_TRUSTED_KEYS_DIR).expanduser().resolve()
    )
    sig_path = Path(sig_path_arg).expanduser().resolve() if sig_path_arg else None
    gate_result = _enforce_signature(
        pkg,
        allow_unsigned=allow_unsigned,
        trusted_keys_dir=trusted_keys_dir,
        sig_path=sig_path,
    )
    if gate_result != 0:
        return gate_result

    contracts_dir = Path(args.contracts_dir or _DEFAULT_CONTRACTS_DIR).expanduser().resolve()
    ecm_py_dir = Path(args.ecm_py_dir or _DEFAULT_ECM_PY_DIR).expanduser().resolve()
    contracts_dir.mkdir(parents=True, exist_ok=True)
    ecm_py_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(pkg) as zf:
        names = zf.namelist()
        if "manifest.json" not in names:
            print(f"error: {pkg.name} has no manifest.json", file=sys.stderr)
            return 2
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))

        # Validate the manifest has the fields the bridge needs.
        for required in ("capability", "ecm_name", "contract_version"):
            if required not in manifest:
                print(
                    f"error: {pkg.name} manifest missing '{required}'",
                    file=sys.stderr,
                )
                return 2

        capability = manifest["capability"]
        slug = _slug(capability)

        # Write the contract JSON the bridge reads at startup.
        contract_path = contracts_dir / f"{slug}.json"
        contract_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True),
            encoding="utf-8",
        )

        # Extract any other files (Python implementation etc.) into ecm_py_dir
        # under a directory named after the slug, keeping the relative layout.
        target = ecm_py_dir / slug
        target.mkdir(parents=True, exist_ok=True)
        extracted_files: list[Path] = []
        any_python_file = False
        for name in names:
            if name == "manifest.json" or name.endswith("/"):
                continue
            dest = target / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(name) as src_f, dest.open("wb") as dst_f:
                shutil.copyfileobj(src_f, dst_f)
            extracted_files.append(dest)
            if name.endswith(".py"):
                any_python_file = True

        # If the package shipped ecm.py, expose the manifest ECM class at the
        # package level so bridge/app/main.py can use the documented import.
        # Skipped if author already shipped one (don't clobber).
        if any_python_file and not (target / "__init__.py").exists():
            if "ecm.py" in names:
                ecm_name = manifest["ecm_name"]
                init_text = (
                    '"""Installed by `aeros ecm install`. See ecm.py for the implementation."""\n'
                    "\n"
                    f"from .ecm import {ecm_name}\n"
                    "\n"
                    f'__all__ = ["{ecm_name}"]\n'
                )
            else:
                init_text = "# Generated by `aeros ecm install`. See package files for the implementation.\n"
            (target / "__init__.py").write_text(init_text, encoding="utf-8")
            extracted_files.append(target / "__init__.py")

    print(f"installed: {capability}")
    print(f"  contract: {_relative_or_abs(contract_path)}")
    if extracted_files:
        print(f"  files:    {len(extracted_files)} into {_relative_or_abs(target)}")
        for f in extracted_files:
            print(f"            - {_relative_or_abs(f)}")

    print()
    print("Next step (manual): register the ECM in bridge/app/main.py:_build_ecm_registry")
    print("  Add the import + registry entry, then `make bridge-down && make bridge-up`.")
    print("  identity_hash WILL flip — registering a new capability is part of identity by design.")
    return 0


# --------------------- uninstall --------------------- #


def _main_py_uninstall_diff(main_py: Path, capability: str, slug: str) -> str | None:
    if not main_py.exists():
        return None

    lines = main_py.read_text(encoding="utf-8").splitlines(keepends=True)
    remove_indexes: set[int] = set()
    imported_symbols: set[str] = set()

    for idx, line in enumerate(lines):
        if f"bridge.app.ecm.{slug} import " in line:
            remove_indexes.add(idx)
            imported = line.split(" import ", 1)[1].strip()
            imported_symbols.update(part.strip() for part in imported.split(","))
        if f'"{capability}"' in line or f"'{capability}'" in line:
            remove_indexes.add(idx)

    for idx, line in enumerate(lines):
        if not any(f"= {symbol}(" in line for symbol in imported_symbols):
            continue
        remove_indexes.add(idx)
        variable = line.split("=", 1)[0].strip()
        if idx + 2 >= len(lines):
            continue
        next_line = lines[idx + 1]
        after_next = lines[idx + 2]
        if (
            f"for cap in {variable}.capabilities:" in next_line
            and f"registry[cap] = {variable}" in after_next
        ):
            remove_indexes.update({idx + 1, idx + 2})

    if not remove_indexes:
        return None

    edited = [line for idx, line in enumerate(lines) if idx not in remove_indexes]
    return "".join(
        difflib.unified_diff(
            lines,
            edited,
            fromfile="bridge/app/main.py",
            tofile="bridge/app/main.py",
        ),
    )


def cmd_uninstall(args: argparse.Namespace) -> int:
    """Remove an installed ECM contract + Python package from the bridge layout."""
    capability = args.capability
    slug = _slug(capability)
    contracts_dir = Path(args.contracts_dir or _DEFAULT_CONTRACTS_DIR).expanduser().resolve()
    ecm_py_dir = Path(args.ecm_py_dir or _DEFAULT_ECM_PY_DIR).expanduser().resolve()
    main_py = Path(args.bridge_main or _DEFAULT_BRIDGE_MAIN).expanduser().resolve()

    contract_path = contracts_dir / f"{slug}.json"
    target = ecm_py_dir / slug
    removed: list[str] = []

    if contract_path.exists():
        contract_path.unlink()
        removed.append(f"contract: {_relative_or_abs(contract_path)}")
    if target.exists():
        if not target.is_dir():
            print(f"error: ECM python target is not a directory: {target}", file=sys.stderr)
            return 2
        shutil.rmtree(target)
        removed.append(f"files:    {_relative_or_abs(target)}")

    if removed:
        print(f"uninstalled: {capability}")
        for item in removed:
            print(f"  {item}")
    else:
        print(f"uninstalled: {capability}")
        print("  already absent: no contract JSON or ECM Python directory found")

    main_text = ""
    if main_py.exists():
        main_text = main_py.read_text(encoding="utf-8")
    if f"bridge.app.ecm.{slug}" in main_text or capability in main_text:
        print()
        print(
            f"warning: {capability} still appears in {_relative_or_abs(main_py)}; "
            "the bridge will still try to register it until you edit main.py.",
            file=sys.stderr,
        )

    print()
    print("Next step (manual): remove the ECM registration from bridge/app/main.py")
    diff = _main_py_uninstall_diff(main_py, capability, slug)
    if diff:
        print(diff, end="" if diff.endswith("\n") else "\n")
    else:
        print(
            f"  No matching {capability!r} registration lines found in {_relative_or_abs(main_py)}."
        )
    print("Then run `make bridge-down && make bridge-up`.")
    print("identity_hash WILL flip — removing a capability changes identity by design.")
    return 0


# --------------------- list --------------------- #


def _walk_contracts(contracts_dir: Path) -> Iterable[tuple[str, dict[str, Any]]]:
    for path in sorted(contracts_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            print(f"warning: cannot read {path.name}: {exc}", file=sys.stderr)
            continue
        if isinstance(data, dict) and "capability" in data:
            yield path.name, data


def cmd_list(args: argparse.Namespace) -> int:
    contracts_dir = Path(args.contracts_dir or _DEFAULT_CONTRACTS_DIR).expanduser().resolve()
    if not contracts_dir.is_dir():
        print(f"error: contracts dir not found: {contracts_dir}", file=sys.stderr)
        return 2

    rows: list[tuple[str, str, str]] = []
    for _filename, data in _walk_contracts(contracts_dir):
        rows.append(
            (
                data.get("capability", "?"),
                data.get("contract_version", "?"),
                data.get("ecm_name", "?"),
            ),
        )
    if not rows:
        print(f"(no ECM contracts in {contracts_dir})")
        return 0

    width_cap = max(len(r[0]) for r in rows)
    width_ver = max(len(r[1]) for r in rows)
    print(f"{'capability'.ljust(width_cap)}  {'version'.ljust(width_ver)}  ecm_name")
    print(f"{'-' * width_cap}  {'-' * width_ver}  {'-' * 16}")
    for cap, ver, name in rows:
        print(f"{cap.ljust(width_cap)}  {ver.ljust(width_ver)}  {name}")
    return 0


# --------------------- inspect --------------------- #


def cmd_inspect(args: argparse.Namespace) -> int:
    contracts_dir = Path(args.contracts_dir or _DEFAULT_CONTRACTS_DIR).expanduser().resolve()

    target = args.capability
    for filename, data in _walk_contracts(contracts_dir):
        if data.get("capability") == target:
            print(f"## {target}  (file: {filename})")
            print(json.dumps(data, indent=2, sort_keys=True))
            return 0

    print(f"error: capability '{target}' not found in {contracts_dir}", file=sys.stderr)
    return 2


# --------------------- key / sign / verify --------------------- #


_DEFAULT_KEY_DIR = Path.home() / ".aeros" / "keys"
_DEFAULT_TRUSTED_KEYS_DIR = _DEFAULT_BRIDGE_ROOT / "configs" / "trusted_keys"


def _key_paths(name: str, key_dir: Path) -> tuple[Path, Path]:
    """Resolve (private, public) paths inside *key_dir* for a given name."""
    if not name or "/" in name or "\\" in name or name.startswith("."):
        raise ValueError(f"invalid key name {name!r}")
    private = key_dir / f"{name}.key"
    public = key_dir / f"{name}.key.pub"
    return private, public


def cmd_key_generate(args: argparse.Namespace) -> int:
    """`aeros ecm key generate --name <NAME>` — write a fresh Ed25519 keypair."""
    from aeros.marketplace.signing import Keypair

    key_dir = Path(args.key_dir or _DEFAULT_KEY_DIR).expanduser().resolve()
    private_path, public_path = _key_paths(args.name, key_dir)
    if private_path.exists() and not args.force:
        print(
            f"error: key {private_path} already exists; pass --force to overwrite",
            file=sys.stderr,
        )
        return 2

    kp = Keypair.generate()
    kp.save(private_path=private_path, public_path=public_path)
    print(f"private key:  {_relative_or_abs(private_path)}  (mode 0600)")
    print(f"public key:   {_relative_or_abs(public_path)}")
    print(f"public hex:   {kp.public_key_hex}")
    print()
    print("Share the public key file with operators; deposit a copy at")
    print(f"  {_relative_or_abs(_DEFAULT_TRUSTED_KEYS_DIR)}/<author>.pub")
    print("on each bridge that should accept this signer's packages.")
    return 0


def cmd_key_list(args: argparse.Namespace) -> int:
    """`aeros ecm key list` — show installed signing keys + trusted PEMs."""
    from aeros.marketplace.signing import KeyFormatError, load_public_key

    key_dir = Path(args.key_dir or _DEFAULT_KEY_DIR).expanduser().resolve()
    trusted_dir = Path(args.trusted_keys_dir or _DEFAULT_TRUSTED_KEYS_DIR).expanduser().resolve()

    print(f"local signing keys ({key_dir}):")
    if not key_dir.is_dir():
        print("  (none — run `aeros ecm key generate --name <NAME>`)")
    else:
        local = sorted(key_dir.glob("*.key.pub"))
        if not local:
            print("  (none — run `aeros ecm key generate --name <NAME>`)")
        for path in local:
            name = path.name.removesuffix(".key.pub")
            try:
                pub = load_public_key(path)
                print(f"  {name:20s}  {pub.hex()}")
            except KeyFormatError as exc:
                print(f"  {name:20s}  ! unreadable: {exc}")

    print()
    print(f"trusted operator keys ({trusted_dir}):")
    if not trusted_dir.is_dir():
        print("  (directory missing — bridge will reject all signed packages)")
        return 0
    trusted = sorted(trusted_dir.glob("*.pub"))
    if not trusted:
        print("  (empty — bridge will reject all signed packages)")
    for path in trusted:
        name = path.stem
        try:
            pub = load_public_key(path)
            print(f"  {name:20s}  {pub.hex()}")
        except KeyFormatError as exc:
            print(f"  {name:20s}  ! unreadable: {exc}")
    return 0


def cmd_sign(args: argparse.Namespace) -> int:
    """`aeros ecm sign <PKG> --key <NAME>` — write <PKG>.sig next to the archive."""
    from aeros.marketplace.signing import (
        KeyFormatError,
        Keypair,
        QuorumPolicyError,
        SignatureEnvelope,
        SignatureFileError,
        load_private_key,
        load_public_key,
        sign_aecm,
    )

    pkg = Path(args.package).expanduser().resolve()
    if not pkg.is_file() or not pkg.name.endswith(ECM_PACKAGE_EXT):
        print(
            f"error: {pkg} is not an existing .aecm archive",
            file=sys.stderr,
        )
        return 2

    key_dir = Path(args.key_dir or _DEFAULT_KEY_DIR).expanduser().resolve()
    private_path, public_path = _key_paths(args.key, key_dir)
    if not private_path.is_file():
        print(
            f"error: signing key {private_path} not found; "
            f"run `aeros ecm key generate --name {args.key}` first",
            file=sys.stderr,
        )
        return 2
    if not public_path.is_file():
        # Reconstruct the public key from the private one if the .pub was deleted.
        priv_raw = load_private_key(private_path)
        kp = Keypair(private_key_bytes=priv_raw, public_key_bytes=b"")
        # Re-derive the public key by saving a fresh PEM to a temp file then loading.
        kp.save(private_path=private_path, public_path=public_path)

    try:
        priv_raw = load_private_key(private_path)
        pub_raw = load_public_key(public_path)
    except KeyFormatError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    append = bool(getattr(args, "append", False))
    quorum_policy = getattr(args, "quorum_policy", None)

    try:
        sig_path = sign_aecm(
            pkg,
            private_key_bytes=priv_raw,
            public_key_bytes=pub_raw,
            signer_name=args.key,
            append=append,
            quorum_policy=quorum_policy,
        )
    except QuorumPolicyError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except SignatureFileError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    try:
        envelope = SignatureEnvelope.from_json(sig_path.read_text(encoding="utf-8"))
        signer_count = len(envelope.signatures)
    except SignatureFileError:
        signer_count = 1

    print(f"signed: {_relative_or_abs(pkg)}")
    print(f"  signer:  {args.key}  ({pub_raw.hex()})")
    print(f"  sig:     {_relative_or_abs(sig_path)}")
    if signer_count > 1 or append:
        print(f"  signers on envelope: {signer_count}")
    if quorum_policy:
        print(f"  quorum_policy hint:  {quorum_policy}")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    """`aeros ecm verify <PKG>` — check the .sig and resolve trust."""
    from aeros.marketplace.signing import (
        QuorumPolicyError,
        load_bridge_quorum_policy,
        verify_aecm,
    )

    pkg = Path(args.package).expanduser().resolve()
    if not pkg.is_file() or not pkg.name.endswith(ECM_PACKAGE_EXT):
        print(
            f"error: {pkg} is not an existing .aecm archive",
            file=sys.stderr,
        )
        return 2

    trusted_dir = Path(args.trusted_keys_dir or _DEFAULT_TRUSTED_KEYS_DIR).expanduser().resolve()
    sig_path = Path(args.sig_path).expanduser().resolve() if args.sig_path else None

    quorum_arg = getattr(args, "quorum", None)
    if quorum_arg:
        quorum = int(quorum_arg)
        policy_repr = f"{quorum}-of-?"
    else:
        try:
            bridge_policy = load_bridge_quorum_policy(_DEFAULT_QUORUM_POLICY_PATH)
        except QuorumPolicyError as exc:
            print(f"error: bridge quorum policy malformed: {exc}", file=sys.stderr)
            return 2
        quorum = bridge_policy.k
        policy_repr = bridge_policy.as_spec()

    result = verify_aecm(
        pkg,
        sig_path=sig_path,
        trusted_keys_dir=trusted_dir,
        quorum=quorum,
    )

    print(f"package:    {_relative_or_abs(pkg)}")
    print(f"quorum:     {policy_repr} (bridge), envelope hint = {result.quorum_policy or 'none'}")
    print(f"signers on envelope: {len(result.signers)}")
    for signer in result.signers:
        trust_label = "trusted" if signer.trusted else "untrusted"
        crypto_label = "✓" if signer.crypto_valid else "✗"
        suffix = f"  ({signer.error})" if signer.error else ""
        print(
            f"  {crypto_label} {signer.signer_name or '(unnamed)'} "
            f"({signer.signer_pubkey_hex[:16]}…) — {trust_label}{suffix}"
        )
    print(f"crypto_valid: {result.crypto_valid_count} | trusted: {result.trusted_count}")
    for note in result.notes:
        print(f"note:       {note}")
    if not result.valid:
        print(f"VERDICT:    INVALID  ({result.error})")
        return 1
    if not result.trusted:
        print("VERDICT:    valid but UNTRUSTED (quorum not met)")
        return 1
    print("VERDICT:    valid and trusted (quorum met)")
    return 0


# --------------------- publish / fetch (network registry) --------------------- #


def _registry_url(args: argparse.Namespace) -> str:
    """Resolve the registry URL from the CLI arg or env fallback."""
    return args.registry or os.environ.get("AEROS_REGISTRY_URL") or "http://127.0.0.1:8765"


def _parse_capability_at_version(spec: str) -> tuple[str, str]:
    """Split ``capability@version`` into a (cap, version) pair.

    Raises ValueError on malformed input — the caller turns it into
    a stderr message + exit code.
    """
    if "@" not in spec:
        raise ValueError(
            f"invalid spec {spec!r}; expected 'capability@version' "
            "(e.g. 'manipulation.fold_and_pinch@1.0.0')"
        )
    cap, version = spec.split("@", 1)
    if not cap or not version:
        raise ValueError(f"invalid spec {spec!r}; capability and version both required")
    return cap, version


def cmd_publish(args: argparse.Namespace) -> int:
    """`aeros ecm publish <PKG> --registry <URL>` — upload a .aecm + .sig."""
    import httpx

    pkg = Path(args.package).expanduser().resolve()
    if not pkg.is_file() or not pkg.name.endswith(ECM_PACKAGE_EXT):
        print(
            f"error: {pkg} is not an existing .aecm archive",
            file=sys.stderr,
        )
        return 2

    capability = args.capability
    version = args.version
    if capability is None or version is None:
        # Try to extract from the manifest inside the .aecm so the operator
        # doesn't have to retype them.
        try:
            with zipfile.ZipFile(pkg) as zf:
                manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            print(
                f"error: couldn't read manifest from {pkg.name} ({exc}); "
                "supply --capability and --version explicitly",
                file=sys.stderr,
            )
            return 2
        capability = capability or manifest.get("capability")
        version = version or manifest.get("contract_version") or manifest.get("version")
        if not capability or not version:
            print(
                "error: manifest missing 'capability' / 'contract_version'; "
                "pass --capability and --version on the CLI",
                file=sys.stderr,
            )
            return 2

    sig_path_arg = args.sig_path
    sig_path: Path | None
    if sig_path_arg:
        sig_path = Path(sig_path_arg).expanduser().resolve()
    else:
        candidate = pkg.with_suffix(pkg.suffix + ".sig")
        sig_path = candidate if candidate.is_file() else None

    publisher = args.publisher or os.environ.get("USER") or "anonymous"
    registry = _registry_url(args).rstrip("/")

    files = {"aecm": (pkg.name, pkg.read_bytes(), "application/octet-stream")}
    if sig_path is not None and sig_path.is_file():
        files["sig"] = (sig_path.name, sig_path.read_bytes(), "application/json")

    data = {"capability": capability, "version": version, "publisher": publisher}

    try:
        resp = httpx.post(
            f"{registry}/publish",
            data=data,
            files=files,
            timeout=30.0,
        )
    except httpx.HTTPError as exc:
        print(f"error: registry POST failed: {exc}", file=sys.stderr)
        return 4

    if resp.status_code == 201:
        manifest = resp.json()
        print(f"published: {capability}@{version}")
        print(f"  registry:  {registry}")
        print(f"  publisher: {publisher}")
        print(f"  sha256:    {manifest.get('aecm_sha256', '?')}")
        print(f"  signed:    {manifest.get('signed', False)}")
        return 0

    if resp.status_code == 409:
        print(
            f"error: {capability}@{version} already published "
            "(immutable registry — bump the version)",
            file=sys.stderr,
        )
        return 4

    print(
        f"error: registry returned HTTP {resp.status_code}: {resp.text[:200]}",
        file=sys.stderr,
    )
    return 4


def cmd_fetch(args: argparse.Namespace) -> int:
    """`aeros ecm fetch <CAP>@<VER> --registry <URL>` — download into --out."""
    import httpx

    try:
        capability, version = _parse_capability_at_version(args.spec)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    registry = _registry_url(args).rstrip("/")
    out_dir = Path(args.out_dir or ".").expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    base = f"{registry}/capabilities/{capability}/{version}"
    aecm_url = f"{base}/aecm"
    sig_url = f"{base}/sig"
    manifest_url = f"{base}/manifest"

    try:
        manifest_resp = httpx.get(manifest_url, timeout=10.0)
    except httpx.HTTPError as exc:
        print(f"error: registry GET failed: {exc}", file=sys.stderr)
        return 4

    if manifest_resp.status_code == 404:
        print(
            f"error: {capability}@{version} not found at {registry}",
            file=sys.stderr,
        )
        return 4
    if manifest_resp.status_code != 200:
        print(
            f"error: manifest GET returned {manifest_resp.status_code}",
            file=sys.stderr,
        )
        return 4
    manifest = manifest_resp.json()

    aecm_resp = httpx.get(aecm_url, timeout=60.0)
    aecm_resp.raise_for_status()
    aecm_name = f"{capability.replace('.', '_')}-{version}.aecm"
    aecm_out = out_dir / aecm_name
    aecm_out.write_bytes(aecm_resp.content)

    sig_out: Path | None = None
    if manifest.get("signed"):
        sig_resp = httpx.get(sig_url, timeout=10.0)
        if sig_resp.status_code == 200:
            sig_out = out_dir / f"{aecm_name}.sig"
            sig_out.write_bytes(sig_resp.content)

    print(f"fetched:   {capability}@{version}")
    print(f"  archive: {_relative_or_abs(aecm_out)}")
    if sig_out is not None:
        print(f"  sig:     {_relative_or_abs(sig_out)}")
    print(f"  sha256:  {manifest.get('aecm_sha256', '?')}")
    print(f"  signed:  {manifest.get('signed', False)}")
    return 0


# --------------------- argparse glue --------------------- #


def register_ecm_commands(subparsers: argparse._SubParsersAction[Any]) -> None:
    """Wire the `aeros ecm <subcommand>` tree onto an existing top-level parser."""
    ecm_parser = subparsers.add_parser(
        "ecm",
        help="Package, install, uninstall, list, inspect, sign, and verify ECMs",
    )
    ecm_sub = ecm_parser.add_subparsers(dest="ecm_command", required=True)

    pkg = ecm_sub.add_parser("package", help="Zip an ECM source directory into a .aecm")
    pkg.add_argument("source", help="Path to a directory containing manifest.json")
    pkg.add_argument(
        "--output-dir",
        "-o",
        default=None,
        help="Where to write the .aecm archive (default: cwd)",
    )
    pkg.set_defaults(func=cmd_package)

    inst = ecm_sub.add_parser("install", help="Unpack an .aecm into the bridge layout")
    inst.add_argument("package", help="Path to a .aecm archive")
    inst.add_argument(
        "--contracts-dir",
        default=None,
        help="Override the contracts target dir (default: bridge/configs/contracts/)",
    )
    inst.add_argument(
        "--ecm-py-dir",
        default=None,
        help="Override the python files target dir (default: bridge/app/ecm/)",
    )
    inst.add_argument(
        "--trusted-keys-dir",
        default=None,
        help="Override trusted-keys dir for the signature gate "
        "(default: bridge/configs/trusted_keys/)",
    )
    inst.add_argument(
        "--sig-path",
        default=None,
        help="Override the .sig file location (default: <package>.sig)",
    )
    inst.add_argument(
        "--allow-unsigned",
        action="store_true",
        help="Skip the signature gate for this install (operator override). "
        "Strictly stronger than AEROS_REQUIRE_SIGNED_ECM.",
    )
    inst.set_defaults(func=cmd_install)

    uninst = ecm_sub.add_parser(
        "uninstall",
        help="Remove an installed ECM from the bridge layout",
    )
    uninst.add_argument("capability", help="Capability name, e.g. 'manipulation.grasp'")
    uninst.add_argument(
        "--contracts-dir",
        default=None,
        help="Override the contracts target dir (default: bridge/configs/contracts/)",
    )
    uninst.add_argument(
        "--ecm-py-dir",
        default=None,
        help="Override the python files target dir (default: bridge/app/ecm/)",
    )
    uninst.add_argument(
        "--bridge-main",
        default=None,
        help="Override bridge/app/main.py path for manual diff detection",
    )
    uninst.set_defaults(func=cmd_uninstall)

    lst = ecm_sub.add_parser("list", help="List installed ECM contracts")
    lst.add_argument(
        "--contracts-dir",
        default=None,
        help="Override the contracts dir to scan",
    )
    lst.set_defaults(func=cmd_list)

    ins = ecm_sub.add_parser("inspect", help="Print one ECM contract's full manifest")
    ins.add_argument("capability", help="Capability name, e.g. 'manipulation.grasp'")
    ins.add_argument(
        "--contracts-dir",
        default=None,
        help="Override the contracts dir to scan",
    )
    ins.set_defaults(func=cmd_inspect)

    # ----- key / sign / verify subtree (Ed25519 ECM signing). ----- #

    key = ecm_sub.add_parser(
        "key",
        help="Manage local Ed25519 signing keypairs",
    )
    key_sub = key.add_subparsers(dest="key_command", required=True)

    key_gen = key_sub.add_parser(
        "generate",
        help="Generate a fresh Ed25519 keypair under ~/.aeros/keys/",
    )
    key_gen.add_argument(
        "--name",
        required=True,
        help="Key name (filename stem); becomes <name>.key + <name>.key.pub",
    )
    key_gen.add_argument(
        "--key-dir",
        default=None,
        help="Override key dir (default: ~/.aeros/keys/)",
    )
    key_gen.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing key with the same name",
    )
    key_gen.set_defaults(func=cmd_key_generate)

    key_ls = key_sub.add_parser(
        "list",
        help="Show local signing keys + the bridge's trusted_keys/ contents",
    )
    key_ls.add_argument(
        "--key-dir",
        default=None,
        help="Override local key dir (default: ~/.aeros/keys/)",
    )
    key_ls.add_argument(
        "--trusted-keys-dir",
        default=None,
        help="Override trusted-keys dir (default: bridge/configs/trusted_keys/)",
    )
    key_ls.set_defaults(func=cmd_key_list)

    sign = ecm_sub.add_parser(
        "sign",
        help="Detached-sign a .aecm archive with a local key",
    )
    sign.add_argument("package", help="Path to a .aecm archive")
    sign.add_argument(
        "--key",
        required=True,
        help="Local key name (under ~/.aeros/keys/<name>.key)",
    )
    sign.add_argument(
        "--key-dir",
        default=None,
        help="Override local key dir (default: ~/.aeros/keys/)",
    )
    sign.add_argument(
        "--append",
        action="store_true",
        help=(
            "Append this signature to an existing <pkg>.sig instead of "
            "rewriting it (for k-of-n multi-signer envelopes). The archive "
            "digest must match the existing envelope."
        ),
    )
    sign.add_argument(
        "--quorum-policy",
        default=None,
        help=(
            "Record an advisory k_of_n quorum hint on the envelope "
            "(e.g. '2_of_3'). Bridges enforce their own policy file."
        ),
    )
    sign.set_defaults(func=cmd_sign)

    ver = ecm_sub.add_parser(
        "verify",
        help="Verify a .aecm signature + check trust against trusted_keys/",
    )
    ver.add_argument("package", help="Path to a .aecm archive")
    ver.add_argument(
        "--sig-path",
        default=None,
        help="Override the .sig file location (default: <package>.sig)",
    )
    ver.add_argument(
        "--trusted-keys-dir",
        default=None,
        help="Override trusted-keys dir (default: bridge/configs/trusted_keys/)",
    )
    ver.add_argument(
        "--quorum",
        type=int,
        default=None,
        help=(
            "Override the verify-time quorum K (default: read from "
            "bridge/configs/quorum_policy.yaml)."
        ),
    )
    ver.set_defaults(func=cmd_verify)

    # ----- network registry publish / fetch ----- #

    pub = ecm_sub.add_parser(
        "publish",
        help="Upload a .aecm + .sig to a network registry",
    )
    pub.add_argument("package", help="Path to a .aecm archive")
    pub.add_argument(
        "--registry",
        default=None,
        help="Registry URL (default: $AEROS_REGISTRY_URL or http://127.0.0.1:8765)",
    )
    pub.add_argument(
        "--capability",
        default=None,
        help="Capability name (default: read from package manifest.json)",
    )
    pub.add_argument(
        "--version",
        default=None,
        help="Version (default: read from package manifest.json contract_version)",
    )
    pub.add_argument(
        "--publisher",
        default=None,
        help="Publisher tag recorded in the registry's manifest (default: $USER)",
    )
    pub.add_argument(
        "--sig-path",
        default=None,
        help="Override the .sig file location (default: <package>.sig if present)",
    )
    pub.set_defaults(func=cmd_publish)

    fetch = ecm_sub.add_parser(
        "fetch",
        help="Download a .aecm + .sig from a network registry",
    )
    fetch.add_argument(
        "spec",
        help="capability@version spec (e.g. 'manipulation.fold_and_pinch@1.0.0')",
    )
    fetch.add_argument(
        "--registry",
        default=None,
        help="Registry URL (default: $AEROS_REGISTRY_URL or http://127.0.0.1:8765)",
    )
    fetch.add_argument(
        "--out-dir",
        default=".",
        help="Where to write the .aecm + .sig (default: cwd)",
    )
    fetch.set_defaults(func=cmd_fetch)
