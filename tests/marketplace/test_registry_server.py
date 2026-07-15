"""Tests for src/aeros/marketplace/registry_server.py — local-fs HTTP
registry. Round-trip publish → list → fetch + manifest semantics +
input validation. Uses ASGITransport so no actual socket binding.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from aeros.marketplace.registry_server import create_app


@pytest.fixture
def registry_root(tmp_path: Path) -> Path:
    """Per-test scratch dir so registry state doesn't leak between cases."""
    root = tmp_path / "registry"
    root.mkdir()
    return root


@pytest.fixture
def app(registry_root: Path):
    return create_app(root_dir=registry_root)


@pytest.fixture
async def client(app):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://reg.test") as c:
        yield c


# ---------------------------------------------------------------------------
# /healthz + /capabilities (empty)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_healthz_reports_root_dir(client, registry_root) -> None:
    resp = await client.get("/healthz")
    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is True
    assert str(registry_root) in body["registry_root"]


@pytest.mark.asyncio
async def test_list_capabilities_empty_on_fresh_registry(client) -> None:
    resp = await client.get("/capabilities")
    assert resp.status_code == 200
    assert resp.json() == {"capabilities": {}}


# ---------------------------------------------------------------------------
# /publish — happy path round-trip
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_publish_then_list_capabilities(client) -> None:
    aecm_bytes = b"PK\x03\x04" + b"x" * 1024
    sig_bytes = b'{"schema_version":"v1","algorithm":"ed25519"}'
    resp = await client.post(
        "/publish",
        data={
            "capability": "manipulation.fold_and_pinch",
            "version": "1.0.0",
            "publisher": "alice",
        },
        files={
            "aecm": ("pkg.aecm", aecm_bytes, "application/octet-stream"),
            "sig": ("pkg.sig", sig_bytes, "application/json"),
        },
    )
    assert resp.status_code == 201
    body = resp.json()
    assert body["capability"] == "manipulation.fold_and_pinch"
    assert body["version"] == "1.0.0"
    assert body["publisher"] == "alice"
    assert body["signed"] is True
    assert body["aecm_sha256"]
    assert resp.headers.get("location")

    listing = (await client.get("/capabilities")).json()["capabilities"]
    assert listing == {"manipulation.fold_and_pinch": ["1.0.0"]}


@pytest.mark.asyncio
async def test_publish_then_fetch_byte_identical(client) -> None:
    aecm_bytes = b"PK\x03\x04" + b"x" * 4096
    sig_bytes = b'{"schema_version":"v1"}'
    await client.post(
        "/publish",
        data={"capability": "perception.locate", "version": "1.2.3"},
        files={
            "aecm": ("pkg.aecm", aecm_bytes, "application/octet-stream"),
            "sig": ("pkg.sig", sig_bytes, "application/json"),
        },
    )

    aecm_resp = await client.get("/capabilities/perception.locate/1.2.3/aecm")
    sig_resp = await client.get("/capabilities/perception.locate/1.2.3/sig")
    assert aecm_resp.status_code == 200
    assert sig_resp.status_code == 200
    assert aecm_resp.content == aecm_bytes
    assert sig_resp.content == sig_bytes


@pytest.mark.asyncio
async def test_publish_without_sig_marks_unsigned(client) -> None:
    resp = await client.post(
        "/publish",
        data={"capability": "x.y", "version": "1.0.0"},
        files={"aecm": ("pkg.aecm", b"unsigned bytes", "application/octet-stream")},
    )
    assert resp.status_code == 201
    assert resp.json()["signed"] is False

    sig_resp = await client.get("/capabilities/x.y/1.0.0/sig")
    assert sig_resp.status_code == 404


@pytest.mark.asyncio
async def test_publish_immutable_409_on_duplicate(client) -> None:
    data = {"capability": "x.y", "version": "1.0.0"}
    files = {"aecm": ("pkg.aecm", b"first", "application/octet-stream")}
    first = await client.post("/publish", data=data, files=files)
    assert first.status_code == 201
    second = await client.post(
        "/publish",
        data=data,
        files={"aecm": ("pkg.aecm", b"second", "application/octet-stream")},
    )
    assert second.status_code == 409
    assert "already published" in second.json()["detail"]


# ---------------------------------------------------------------------------
# Manifest endpoint
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_manifest_returns_publisher_and_sha256(client) -> None:
    aecm_bytes = b"contents"
    await client.post(
        "/publish",
        data={"capability": "x.y", "version": "1.0.0", "publisher": "bob"},
        files={"aecm": ("pkg.aecm", aecm_bytes, "application/octet-stream")},
    )
    manifest = (await client.get("/capabilities/x.y/1.0.0/manifest")).json()
    assert manifest["publisher"] == "bob"
    # Manifest sha matches what hashing the bytes ourselves gives.
    import hashlib

    assert manifest["aecm_sha256"] == hashlib.sha256(aecm_bytes).hexdigest()
    assert manifest["signed"] is False


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_invalid_capability_name_rejected(client) -> None:
    resp = await client.post(
        "/publish",
        data={"capability": "INVALID-NAME", "version": "1.0.0"},
        files={"aecm": ("pkg.aecm", b"x", "application/octet-stream")},
    )
    assert resp.status_code == 400


@pytest.mark.asyncio
async def test_invalid_version_rejected(client) -> None:
    resp = await client.post(
        "/publish",
        data={"capability": "x.y", "version": "not-a-semver"},
        files={"aecm": ("pkg.aecm", b"x", "application/octet-stream")},
    )
    assert resp.status_code == 400


@pytest.mark.asyncio
async def test_unknown_capability_lookups_404(client) -> None:
    assert (await client.get("/capabilities/x.y/versions")).status_code == 404
    assert (await client.get("/capabilities/x.y/1.0.0/manifest")).status_code == 404
    assert (await client.get("/capabilities/x.y/1.0.0/aecm")).status_code == 404
    assert (await client.get("/capabilities/x.y/1.0.0/sig")).status_code == 404


# ---------------------------------------------------------------------------
# Resource cleanup
# ---------------------------------------------------------------------------
# Each UploadFile is backed by a SpooledTemporaryFile that rolls over to
# disk past 1 MiB. Modern FastAPI also auto-closes form data after the
# response via an exit-stack callback, so a "close was called at least
# once" check would pass even without our finally block. To prove the
# route's explicit close fires (freeing the temp file *before* the
# response, not at request teardown), the tests below count close()
# calls — we expect two per file: ours from the finally, then FastAPI's
# from the post-response cleanup.


@pytest.mark.asyncio
async def test_publish_closes_uploadfile_resources_on_success(monkeypatch, client) -> None:
    from starlette.datastructures import UploadFile as _UploadFile

    closed: list[str | None] = []
    orig_close = _UploadFile.close

    async def tracking_close(self: _UploadFile) -> None:
        closed.append(self.filename)
        await orig_close(self)

    monkeypatch.setattr(_UploadFile, "close", tracking_close)

    resp = await client.post(
        "/publish",
        data={"capability": "x.y", "version": "1.0.0"},
        files={
            "aecm": ("pkg.aecm", b"a" * 4096, "application/octet-stream"),
            "sig": ("pkg.sig", b"s" * 4096, "application/json"),
        },
    )
    assert resp.status_code == 201
    assert closed.count("pkg.aecm") == 2
    assert closed.count("pkg.sig") == 2


@pytest.mark.asyncio
async def test_publish_closes_uploadfile_resources_on_validation_error(monkeypatch, client) -> None:
    # Validation rejects before any read; the temp files must still close.
    from starlette.datastructures import UploadFile as _UploadFile

    closed: list[str | None] = []
    orig_close = _UploadFile.close

    async def tracking_close(self: _UploadFile) -> None:
        closed.append(self.filename)
        await orig_close(self)

    monkeypatch.setattr(_UploadFile, "close", tracking_close)

    resp = await client.post(
        "/publish",
        data={"capability": "INVALID-NAME", "version": "1.0.0"},
        files={
            "aecm": ("pkg.aecm", b"a" * 4096, "application/octet-stream"),
            "sig": ("pkg.sig", b"s" * 4096, "application/json"),
        },
    )
    assert resp.status_code == 400
    assert closed.count("pkg.aecm") == 2
    assert closed.count("pkg.sig") == 2


@pytest.mark.asyncio
async def test_publish_closes_uploadfile_resources_on_duplicate_409(monkeypatch, client) -> None:
    # First publish wins. Second publish hits the 409 branch before
    # reading the new UploadFiles, but those files must still close.
    from starlette.datastructures import UploadFile as _UploadFile

    await client.post(
        "/publish",
        data={"capability": "x.y", "version": "1.0.0"},
        files={"aecm": ("pkg.aecm", b"first", "application/octet-stream")},
    )

    closed: list[str | None] = []
    orig_close = _UploadFile.close

    async def tracking_close(self: _UploadFile) -> None:
        closed.append(self.filename)
        await orig_close(self)

    monkeypatch.setattr(_UploadFile, "close", tracking_close)

    resp = await client.post(
        "/publish",
        data={"capability": "x.y", "version": "1.0.0"},
        files={
            "aecm": ("dup.aecm", b"second", "application/octet-stream"),
            "sig": ("dup.sig", b"second-sig", "application/json"),
        },
    )
    assert resp.status_code == 409
    assert closed.count("dup.aecm") == 2
    assert closed.count("dup.sig") == 2


@pytest.mark.asyncio
async def test_versions_endpoint_lists_in_sorted_order(client) -> None:
    for version in ("1.2.0", "1.0.0", "1.10.0"):
        await client.post(
            "/publish",
            data={"capability": "x.y", "version": version},
            files={"aecm": ("pkg.aecm", b"v" + version.encode(), "application/octet-stream")},
        )
    versions = (await client.get("/capabilities/x.y/versions")).json()["versions"]
    # Lexicographic sort, not semver — the registry is intentionally
    # dumb about ordering. Clients walk the list and pick.
    assert versions == ["1.0.0", "1.10.0", "1.2.0"]
