"""Tests for VersionRegistry (aiosqlite backend)."""

from __future__ import annotations

import pytest

from aeros.evolution.registry import VersionRegistry
from aeros.evolution.types import (
    ChangeType,
    ContractDiff,
    InvalidStatusTransitionError,
    PolicyImpact,
    VersionMetadata,
    VersionStatus,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_metadata(
    ecm_id: str = "ecm-001",
    version: str = "1.0.0",
    status: VersionStatus = VersionStatus.DRAFT,
    **kwargs: object,
) -> VersionMetadata:
    """Create a minimal VersionMetadata for tests."""
    return VersionMetadata(
        ecm_id=ecm_id,
        version=version,
        status=status,
        author="test-author",
        **kwargs,  # type: ignore[arg-type]
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.unit
async def test_register_new_version_has_draft_status() -> None:
    """Registering a new version stores it as DRAFT."""
    async with VersionRegistry() as reg:
        meta = make_metadata()
        await reg.register(meta)
        stored = await reg.get("ecm-001", "1.0.0")
        assert stored is not None
        assert stored.status == VersionStatus.DRAFT


@pytest.mark.unit
async def test_update_status_draft_to_published() -> None:
    """DRAFT → PUBLISHED is a valid transition."""
    async with VersionRegistry() as reg:
        await reg.register(make_metadata())
        await reg.update_status("ecm-001", "1.0.0", VersionStatus.PUBLISHED)
        stored = await reg.get("ecm-001", "1.0.0")
        assert stored is not None
        assert stored.status == VersionStatus.PUBLISHED


@pytest.mark.unit
async def test_update_status_published_to_deprecated() -> None:
    """PUBLISHED → DEPRECATED is a valid transition."""
    async with VersionRegistry() as reg:
        await reg.register(make_metadata())
        await reg.update_status("ecm-001", "1.0.0", VersionStatus.PUBLISHED)
        await reg.update_status("ecm-001", "1.0.0", VersionStatus.DEPRECATED)
        stored = await reg.get("ecm-001", "1.0.0")
        assert stored is not None
        assert stored.status == VersionStatus.DEPRECATED


@pytest.mark.unit
async def test_update_status_deprecated_to_archived() -> None:
    """DEPRECATED → ARCHIVED is a valid transition."""
    async with VersionRegistry() as reg:
        await reg.register(make_metadata())
        await reg.update_status("ecm-001", "1.0.0", VersionStatus.PUBLISHED)
        await reg.update_status("ecm-001", "1.0.0", VersionStatus.DEPRECATED)
        await reg.update_status("ecm-001", "1.0.0", VersionStatus.ARCHIVED)
        stored = await reg.get("ecm-001", "1.0.0")
        assert stored is not None
        assert stored.status == VersionStatus.ARCHIVED


@pytest.mark.unit
async def test_invalid_transition_archived_to_published() -> None:
    """ARCHIVED → PUBLISHED raises InvalidStatusTransitionError."""
    async with VersionRegistry() as reg:
        await reg.register(make_metadata())
        await reg.update_status("ecm-001", "1.0.0", VersionStatus.PUBLISHED)
        await reg.update_status("ecm-001", "1.0.0", VersionStatus.DEPRECATED)
        await reg.update_status("ecm-001", "1.0.0", VersionStatus.ARCHIVED)
        with pytest.raises(InvalidStatusTransitionError):
            await reg.update_status("ecm-001", "1.0.0", VersionStatus.PUBLISHED)


@pytest.mark.unit
async def test_invalid_transition_draft_to_deprecated() -> None:
    """DRAFT → DEPRECATED raises InvalidStatusTransitionError."""
    async with VersionRegistry() as reg:
        await reg.register(make_metadata())
        with pytest.raises(InvalidStatusTransitionError):
            await reg.update_status("ecm-001", "1.0.0", VersionStatus.DEPRECATED)


@pytest.mark.unit
async def test_list_versions_by_ecm_id() -> None:
    """list_versions filtered by ecm_id returns only matching records."""
    async with VersionRegistry() as reg:
        await reg.register(make_metadata(ecm_id="ecm-001", version="1.0.0"))
        await reg.register(make_metadata(ecm_id="ecm-001", version="2.0.0"))
        await reg.register(make_metadata(ecm_id="ecm-002", version="1.0.0"))

        result = await reg.list_versions(ecm_id="ecm-001")
        assert len(result) == 2
        assert all(m.ecm_id == "ecm-001" for m in result)


@pytest.mark.unit
async def test_list_versions_by_status() -> None:
    """list_versions filtered by status returns only matching records."""
    async with VersionRegistry() as reg:
        await reg.register(make_metadata(ecm_id="ecm-001", version="1.0.0"))
        await reg.register(make_metadata(ecm_id="ecm-001", version="2.0.0"))
        await reg.update_status("ecm-001", "1.0.0", VersionStatus.PUBLISHED)

        drafts = await reg.list_versions(status=VersionStatus.DRAFT)
        published = await reg.list_versions(status=VersionStatus.PUBLISHED)

        assert len(drafts) == 1
        assert drafts[0].version == "2.0.0"
        assert len(published) == 1
        assert published[0].version == "1.0.0"


@pytest.mark.unit
async def test_get_latest_published_returns_most_recent() -> None:
    """get_latest_published returns the version with the latest published_at."""
    async with VersionRegistry() as reg:
        await reg.register(make_metadata(version="1.0.0", published_at="2024-01-01T00:00:00+00:00"))
        await reg.register(make_metadata(version="2.0.0", published_at="2024-06-01T00:00:00+00:00"))
        await reg.update_status("ecm-001", "1.0.0", VersionStatus.PUBLISHED)
        await reg.update_status("ecm-001", "2.0.0", VersionStatus.PUBLISHED)

        latest = await reg.get_latest_published("ecm-001")
        assert latest is not None
        assert latest.version == "2.0.0"


@pytest.mark.unit
async def test_get_not_found_returns_none() -> None:
    """get() returns None when the (ecm_id, version) pair does not exist."""
    async with VersionRegistry() as reg:
        result = await reg.get("nonexistent", "0.0.0")
        assert result is None


@pytest.mark.unit
async def test_version_metadata_is_frozen() -> None:
    """VersionMetadata is a frozen dataclass — mutation raises FrozenInstanceError."""
    meta = make_metadata()
    with pytest.raises((AttributeError, TypeError)):
        meta.status = VersionStatus.PUBLISHED  # type: ignore[misc]


@pytest.mark.unit
async def test_duplicate_register_raises_value_error() -> None:
    """Registering the same (ecm_id, version) twice raises ValueError."""
    async with VersionRegistry() as reg:
        await reg.register(make_metadata())
        with pytest.raises(ValueError, match="already exists"):
            await reg.register(make_metadata())


@pytest.mark.unit
async def test_persistence_across_open_close(tmp_path: object) -> None:
    """Data survives closing and reopening the registry from disk."""
    import pathlib

    db_file = pathlib.Path(str(tmp_path)) / "test.db"

    async with VersionRegistry(db_file) as reg:
        await reg.register(make_metadata())
        await reg.update_status("ecm-001", "1.0.0", VersionStatus.PUBLISHED)

    # Re-open and verify data is still there
    async with VersionRegistry(db_file) as reg2:
        stored = await reg2.get("ecm-001", "1.0.0")
        assert stored is not None
        assert stored.status == VersionStatus.PUBLISHED


@pytest.mark.unit
async def test_empty_list_versions() -> None:
    """list_versions on empty registry returns empty list."""
    async with VersionRegistry() as reg:
        result = await reg.list_versions()
        assert result == []


@pytest.mark.unit
async def test_register_with_contract_diff_and_policy_impact() -> None:
    """ContractDiff and PolicyImpact are serialised and deserialised correctly."""
    diff = ContractDiff(
        ecm_id="ecm-001",
        old_version="0.9.0",
        new_version="1.0.0",
        change_type=ChangeType.MAJOR,
        changed_dimensions=("arm", "gripper"),
        breaking_changes=("removed_skill",),
        additions=("new_param",),
        removals=("old_param",),
    )
    impact = PolicyImpact(
        affected_policies=("policy-a",),
        new_permissions_required=("perm-x",),
        removed_permissions=("perm-y",),
        risk_delta=1.5,
    )
    meta = VersionMetadata(
        ecm_id="ecm-001",
        version="1.0.0",
        status=VersionStatus.DRAFT,
        contract_diff=diff,
        policy_impact=impact,
    )

    async with VersionRegistry() as reg:
        await reg.register(meta)
        stored = await reg.get("ecm-001", "1.0.0")

    assert stored is not None
    assert stored.contract_diff == diff
    assert stored.policy_impact == impact


@pytest.mark.unit
async def test_get_latest_published_no_published_versions() -> None:
    """get_latest_published returns None when no version is PUBLISHED."""
    async with VersionRegistry() as reg:
        await reg.register(make_metadata(ecm_id="ecm-999", version="1.0.0"))
        result = await reg.get_latest_published("ecm-999")
        assert result is None


@pytest.mark.unit
async def test_update_status_not_found_raises_key_error() -> None:
    """update_status raises KeyError for a non-existent (ecm_id, version)."""
    async with VersionRegistry() as reg:
        with pytest.raises(KeyError):
            await reg.update_status("ghost", "0.0.0", VersionStatus.PUBLISHED)
