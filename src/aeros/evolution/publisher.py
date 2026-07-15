"""ECM publish workflow: validate, diff, impact-check, register.

ECMPublisher orchestrates the steps required to promote a new ECM package
from an on-disk path to a PUBLISHED entry in the VersionRegistry.
"""

from __future__ import annotations

import hashlib
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from aeros.evolution.registry import VersionRegistry
from aeros.evolution.types import (
    ChangeType,
    ContractDiff,
    PolicyImpact,
    PublishResult,
    VersionMetadata,
    VersionStatus,
    emit_audit,
)
from aeros.governance.contracts.parser import ContractParser

logger = logging.getLogger(__name__)

# Name of the required contract file inside an ECM package directory.
_CONTRACT_FILENAME = "ecm-contract.yaml"


class ECMPublisher:
    """Workflow coordinator for publishing a new ECM contract version.

    Depends on an external *diff_engine* (the evolution ``DiffEngine``) and an
    *audit_logger* for immutable event recording.

    If *diff_engine* is ``None`` or its ``contract_diff`` method is not yet
    implemented, a fallback no-op diff (ChangeType.NONE) is used.
    """

    def __init__(
        self,
        registry: VersionRegistry,
        diff_engine: Any,
        audit_logger: Any,
        contract_parser: ContractParser | None = None,
    ) -> None:
        """Wire up dependencies required for the publish workflow."""
        self._registry = registry
        self._diff_engine = diff_engine
        self._audit_logger = audit_logger
        self._contract_parser = contract_parser or ContractParser()

    async def publish(
        self,
        ecm_id: str,
        version: str,
        ecm_package_path: Path,
        changelog: str,
        author: str,
        tags: tuple[str, ...] = (),
    ) -> PublishResult:
        """Publish a new ECM version through validation, diffing, and registration.

        Steps executed in order:
        1. Validate the package path exists and compute its SHA-256 checksum.
        2. Confirm ``ecm-contract.yaml`` is present inside the package directory.
        3. Query the registry for the current PUBLISHED version.
        4. Compute a ``ContractDiff`` via DiffEngine (or use a NONE fallback).
        5. Derive ``PolicyImpact`` from the diff.
        6. Register the new ``VersionMetadata`` as DRAFT.
        7. Transition to PUBLISHED.
        8. Emit an audit log event.

        Returns ``PublishResult(success=False, error=...)`` on any failure
        rather than raising, so callers can handle errors uniformly.
        """
        # Step 1: validate package path and compute checksum
        if not ecm_package_path.exists():
            return PublishResult(
                success=False,
                ecm_id=ecm_id,
                version=version,
                error=f"Package path does not exist: {ecm_package_path}",
            )

        try:
            checksum = _compute_checksum(ecm_package_path)
        except OSError as exc:
            return PublishResult(
                success=False,
                ecm_id=ecm_id,
                version=version,
                error=f"Failed to compute checksum: {exc}",
            )

        # Step 2: confirm contract file exists
        contract_file = ecm_package_path / _CONTRACT_FILENAME
        if not contract_file.exists():
            return PublishResult(
                success=False,
                ecm_id=ecm_id,
                version=version,
                error=f"Missing {_CONTRACT_FILENAME} in {ecm_package_path}",
            )

        # Step 3: look up previously PUBLISHED version
        try:
            previous = await self._registry.get_latest_published(ecm_id)
        except Exception as exc:  # noqa: BLE001
            return PublishResult(
                success=False,
                ecm_id=ecm_id,
                version=version,
                error=f"Registry lookup failed: {exc}",
            )

        # Step 4: compute ContractDiff (with DiffEngine fallback)
        # Parse the new contract from disk; attempt to locate the old contract.
        contract_diff: ContractDiff | None = None
        if previous is not None:
            contract_diff = _compute_contract_diff(
                self._diff_engine,
                self._contract_parser,
                ecm_id=ecm_id,
                old_version=previous.version,
                new_version=version,
                new_contract_file=contract_file,
            )

        # Step 5: derive PolicyImpact from diff
        policy_impact: PolicyImpact | None = None
        if contract_diff is not None:
            policy_impact = _derive_policy_impact(contract_diff)

        # Step 6: register as DRAFT
        published_at = datetime.now(tz=UTC).isoformat()
        metadata = VersionMetadata(
            ecm_id=ecm_id,
            version=version,
            status=VersionStatus.DRAFT,
            published_at=published_at,
            changelog=changelog,
            contract_diff=contract_diff,
            policy_impact=policy_impact,
            checksum=checksum,
            author=author,
            tags=tags,
        )

        try:
            await self._registry.register(metadata)
        except ValueError as exc:
            return PublishResult(
                success=False,
                ecm_id=ecm_id,
                version=version,
                error=str(exc),
            )

        # Step 7: transition new version to PUBLISHED
        try:
            await self._registry.update_status(ecm_id, version, VersionStatus.PUBLISHED)
        except Exception as exc:  # noqa: BLE001
            return PublishResult(
                success=False,
                ecm_id=ecm_id,
                version=version,
                error=f"Failed to publish: {exc}",
            )

        # Step 7b: deprecate the old PUBLISHED version to enforce single-active invariant.
        # This ensures rollback can always find exactly one previous DEPRECATED version.
        if previous is not None:
            try:
                await self._registry.update_status(
                    ecm_id, previous.version, VersionStatus.DEPRECATED
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Failed to deprecate old version %s for %s: %s", previous.version, ecm_id, exc
                )

        # Step 8: emit audit log event
        await emit_audit(
            self._audit_logger,
            event_type="ecm_published",
            source=author,
            action=f"publish:{ecm_id}:{version}",
            decision="ok",
            context={"ecm_id": ecm_id, "version": version, "author": author},
        )

        logger.info("Published ECM %s version %s by %s", ecm_id, version, author)

        return PublishResult(
            success=True,
            ecm_id=ecm_id,
            version=version,
            contract_diff=contract_diff,
            policy_impact=policy_impact,
        )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _compute_checksum(path: Path) -> str:
    """Return SHA-256 hex digest.

    If *path* is a directory, hashes each file in sorted order and produces
    a digest of the combined content.  If *path* is a file, hashes it directly.
    """
    sha = hashlib.sha256()
    if path.is_dir():
        for child in sorted(path.rglob("*")):
            if child.is_file():
                sha.update(child.read_bytes())
    else:
        sha.update(path.read_bytes())
    return sha.hexdigest()


def _compute_contract_diff(
    diff_engine: Any,
    contract_parser: ContractParser,
    *,
    ecm_id: str,
    old_version: str,
    new_version: str,
    new_contract_file: Path,
) -> ContractDiff:
    """Call DiffEngine.contract_diff with ECMContract objects; fall back to NONE diff.

    Parses the new contract from *new_contract_file*.  Attempts to reconstruct
    the old contract from the same directory structure (../old_version/ecm-contract.yaml
    relative to the new package) or falls back gracefully if unavailable.
    DiffEngine expects two ECMContract objects, not version strings.
    """
    _fallback = ContractDiff(
        ecm_id=ecm_id,
        old_version=old_version,
        new_version=new_version,
        change_type=ChangeType.NONE,
    )

    if diff_engine is None:
        return _fallback

    # Parse new contract.
    try:
        new_contract = contract_parser.parse_file(new_contract_file)
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Failed to parse new contract %s: %s — using NONE fallback", new_contract_file, exc
        )
        return _fallback

    # Attempt to locate old contract: sibling directory named old_version.
    old_contract_file = new_contract_file.parent.parent / old_version / _CONTRACT_FILENAME
    if not old_contract_file.exists():
        logger.warning("Old contract file not found at %s — using NONE fallback", old_contract_file)
        return _fallback

    try:
        old_contract = contract_parser.parse_file(old_contract_file)
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Failed to parse old contract %s: %s — using NONE fallback", old_contract_file, exc
        )
        return _fallback

    try:
        result: ContractDiff = diff_engine.contract_diff(old_contract, new_contract)
        return result
    except NotImplementedError:
        return _fallback
    except Exception as exc:  # noqa: BLE001
        logger.warning("DiffEngine.contract_diff failed: %s — using NONE fallback", exc)
        return _fallback


def _derive_policy_impact(diff: ContractDiff) -> PolicyImpact:
    """Derive PolicyImpact from a ContractDiff.

    Treats each breaking change as a removed permission and each addition as
    a new permission required.  Risk delta is 0.5 per breaking change.
    """
    return PolicyImpact(
        affected_policies=diff.changed_dimensions,
        new_permissions_required=diff.additions,
        removed_permissions=diff.removals,
        risk_delta=len(diff.breaking_changes) * 0.5,
    )
