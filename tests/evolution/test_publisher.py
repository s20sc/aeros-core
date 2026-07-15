"""Tests for ECMPublisher publish workflow."""

from __future__ import annotations

import pathlib
from typing import Any
from unittest.mock import MagicMock

import pytest

from aeros.evolution.publisher import ECMPublisher
from aeros.evolution.registry import VersionRegistry
from aeros.evolution.types import (
    ChangeType,
    ContractDiff,
    VersionStatus,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def audit_logger() -> MagicMock:
    """Return a mock audit logger with a .log() method."""
    mock = MagicMock()
    mock.log = MagicMock()
    return mock


@pytest.fixture()
def diff_engine_none() -> None:
    """No DiffEngine — triggers NONE fallback in publisher."""
    return None


async def make_registry_and_publisher(
    diff_engine: Any,
    audit_logger: Any,
) -> tuple[VersionRegistry, ECMPublisher]:
    """Create an initialised in-memory registry and a publisher wired to it."""
    reg = VersionRegistry()
    await reg.initialize()
    pub = ECMPublisher(registry=reg, diff_engine=diff_engine, audit_logger=audit_logger)
    return reg, pub


_MINIMAL_CONTRACT = """\
name: ecm-test
version: '1.0.0'
"""


def make_package_dir(
    tmp_path: pathlib.Path,
    include_contract: bool = True,
    contract_content: str = _MINIMAL_CONTRACT,
) -> pathlib.Path:
    """Create a minimal ECM package directory on disk."""
    pkg = tmp_path / "my-ecm-pkg"
    pkg.mkdir(parents=True, exist_ok=True)
    if include_contract:
        (pkg / "ecm-contract.yaml").write_text(contract_content)
    (pkg / "manifest.json").write_text('{"name": "test"}\n')
    return pkg


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.unit
async def test_publish_success_returns_true(
    tmp_path: pathlib.Path,
    audit_logger: MagicMock,
) -> None:
    """A valid publish call returns PublishResult(success=True)."""
    reg, pub = await make_registry_and_publisher(None, audit_logger)
    pkg = make_package_dir(tmp_path)

    result = await pub.publish("ecm-001", "1.0.0", pkg, "Initial release", "alice")

    assert result.success is True
    assert result.ecm_id == "ecm-001"
    assert result.version == "1.0.0"
    assert result.error is None

    # Verify the version is PUBLISHED in registry
    stored = await reg.get("ecm-001", "1.0.0")
    assert stored is not None
    assert stored.status == VersionStatus.PUBLISHED

    await reg.aclose()


@pytest.mark.unit
async def test_publish_bad_path_returns_error(
    tmp_path: pathlib.Path,
    audit_logger: MagicMock,
) -> None:
    """Publishing a non-existent path returns success=False."""
    reg, pub = await make_registry_and_publisher(None, audit_logger)
    bad_path = tmp_path / "does-not-exist"

    result = await pub.publish("ecm-001", "1.0.0", bad_path, "release", "bob")

    assert result.success is False
    assert result.error is not None
    assert "does not exist" in result.error.lower() or "not exist" in result.error.lower()

    await reg.aclose()


@pytest.mark.unit
async def test_publish_missing_contract_returns_error(
    tmp_path: pathlib.Path,
    audit_logger: MagicMock,
) -> None:
    """Publishing a package without ecm-contract.yaml returns success=False."""
    reg, pub = await make_registry_and_publisher(None, audit_logger)
    pkg = make_package_dir(tmp_path, include_contract=False)

    result = await pub.publish("ecm-001", "1.0.0", pkg, "release", "carol")

    assert result.success is False
    assert result.error is not None
    assert "ecm-contract.yaml" in result.error


@pytest.mark.unit
async def test_publish_computes_checksum(
    tmp_path: pathlib.Path,
    audit_logger: MagicMock,
) -> None:
    """Publish stores a non-empty SHA-256 checksum in the registry."""
    reg, pub = await make_registry_and_publisher(None, audit_logger)
    pkg = make_package_dir(tmp_path)

    await pub.publish("ecm-001", "1.0.0", pkg, "release", "dave")

    stored = await reg.get("ecm-001", "1.0.0")
    assert stored is not None
    assert len(stored.checksum) == 64  # SHA-256 hex = 64 chars
    assert all(c in "0123456789abcdef" for c in stored.checksum)

    await reg.aclose()


@pytest.mark.unit
async def test_publish_computes_contract_diff_when_previous_exists(
    tmp_path: pathlib.Path,
    audit_logger: MagicMock,
) -> None:
    """Second publish for same ecm_id produces a ContractDiff in the result."""
    reg, pub = await make_registry_and_publisher(None, audit_logger)
    pkg1 = make_package_dir(tmp_path / "v1")
    pkg2 = make_package_dir(tmp_path / "v2")

    # First publish — no previous version
    r1 = await pub.publish("ecm-001", "1.0.0", pkg1, "initial", "alice")
    assert r1.success is True
    assert r1.contract_diff is None  # No previous version exists

    # Second publish — should diff against first
    r2 = await pub.publish("ecm-001", "2.0.0", pkg2, "update", "alice")
    assert r2.success is True
    assert r2.contract_diff is not None
    assert r2.contract_diff.old_version == "1.0.0"
    assert r2.contract_diff.new_version == "2.0.0"

    await reg.aclose()


@pytest.mark.unit
async def test_publish_computes_policy_impact(
    tmp_path: pathlib.Path,
    audit_logger: MagicMock,
) -> None:
    """Second publish produces a PolicyImpact alongside the ContractDiff."""
    # Use a diff_engine that returns a non-trivial diff.
    # Both packages share the same parent so the publisher can locate the old
    # contract via the sibling-directory convention (../old_version/ecm-contract.yaml).
    diff_engine = MagicMock()
    diff_engine.contract_diff.return_value = ContractDiff(
        ecm_id="ecm-001",
        old_version="1.0.0",
        new_version="2.0.0",
        change_type=ChangeType.MINOR,
        additions=("new_skill",),
        removals=("old_skill",),
        breaking_changes=("breaking",),
    )

    # Both packages live under the same base dir so sibling lookup works:
    # pkg2 is at base/2.0.0/my-ecm-pkg, and the old contract is at base/1.0.0/ecm-contract.yaml.
    base = tmp_path / "pkgs"
    pkg1 = make_package_dir(base / "1.0.0")
    pkg2 = make_package_dir(base / "2.0.0")
    # Write old contract as a sibling: base/2.0.0/my-ecm-pkg/../1.0.0/ecm-contract.yaml
    # Our lookup is: new_contract_file.parent.parent / old_version / "ecm-contract.yaml"
    # = base/2.0.0/my-ecm-pkg/../1.0.0/ecm-contract.yaml = base/2.0.0/1.0.0/ecm-contract.yaml
    # That doesn't match pkg1 location. Instead write contract at the expected path:
    old_contract_dir = pkg2.parent / "1.0.0"
    old_contract_dir.mkdir(parents=True, exist_ok=True)
    (old_contract_dir / "ecm-contract.yaml").write_text(_MINIMAL_CONTRACT)

    reg, pub = await make_registry_and_publisher(diff_engine, audit_logger)

    await pub.publish("ecm-001", "1.0.0", pkg1, "initial", "alice")
    r2 = await pub.publish("ecm-001", "2.0.0", pkg2, "update", "alice")

    assert r2.success is True
    assert r2.policy_impact is not None
    # risk_delta = 0.5 per breaking change; we have 1 breaking change
    assert r2.policy_impact.risk_delta == pytest.approx(0.5)

    await reg.aclose()


@pytest.mark.unit
async def test_duplicate_publish_returns_error(
    tmp_path: pathlib.Path,
    audit_logger: MagicMock,
) -> None:
    """Publishing the same (ecm_id, version) twice returns success=False on second."""
    reg, pub = await make_registry_and_publisher(None, audit_logger)
    pkg = make_package_dir(tmp_path)

    r1 = await pub.publish("ecm-001", "1.0.0", pkg, "first", "alice")
    assert r1.success is True

    r2 = await pub.publish("ecm-001", "1.0.0", pkg, "duplicate", "alice")
    assert r2.success is False
    assert r2.error is not None

    await reg.aclose()


@pytest.mark.unit
async def test_publish_calls_audit_logger(
    tmp_path: pathlib.Path,
    audit_logger: MagicMock,
) -> None:
    """Successful publish emits exactly one audit log event."""
    reg, pub = await make_registry_and_publisher(None, audit_logger)
    pkg = make_package_dir(tmp_path)

    result = await pub.publish("ecm-001", "1.0.0", pkg, "release", "eve", tags=("stable",))

    assert result.success is True
    audit_logger.log.assert_called_once()

    await reg.aclose()


@pytest.mark.unit
async def test_publish_stores_tags_and_author(
    tmp_path: pathlib.Path,
    audit_logger: MagicMock,
) -> None:
    """Tags and author are persisted in the registry after publish."""
    reg, pub = await make_registry_and_publisher(None, audit_logger)
    pkg = make_package_dir(tmp_path)

    await pub.publish("ecm-001", "1.0.0", pkg, "release", "frank", tags=("stable", "lts"))

    stored = await reg.get("ecm-001", "1.0.0")
    assert stored is not None
    assert stored.author == "frank"
    assert "stable" in stored.tags
    assert "lts" in stored.tags

    await reg.aclose()
