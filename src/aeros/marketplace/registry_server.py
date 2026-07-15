"""Local-fs HTTP registry server for ECM packages.

The marketplace's MVP "where do .aecm files come from" answer:
publishers POST signed packages here, operators fetch them by
``capability@version`` before installing. Storage is a flat directory
tree the operator can mirror to S3 / a CDN later without changing the
client surface.

Layout under ``root_dir`` (default ``~/.aeros/registry/``)::

    {capability}/
      {version}/
        package.aecm           — the canonical archive
        package.aecm.sig       — detached signature (optional)
        manifest.json          — bookkeeping (publisher, signer, sha256)

Endpoints (all JSON / file streams; no auth, no quota — local-first):

    GET  /healthz                                   liveness probe
    GET  /capabilities                               list of (cap, [versions])
    GET  /capabilities/{cap}/versions               versions for one cap
    GET  /capabilities/{cap}/{ver}/manifest         publisher metadata
    GET  /capabilities/{cap}/{ver}/aecm             archive bytes
    GET  /capabilities/{cap}/{ver}/sig              signature bytes (404 if unsigned)
    POST /publish                                    multipart upload (aecm + optional sig)

The server is intentionally small — one file, no DB, no auth. A
production deployment swaps the filesystem backend for S3 + adds a
gateway in front (see :mod:`src.aeros.marketplace.gateway`); the
client API surface stays unchanged so :func:`aeros ecm publish` /
:func:`aeros ecm fetch` work against either backend.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse

logger = logging.getLogger(__name__)


_CAP_NAME_RE = re.compile(r"^[a-z0-9_]+\.[a-z0-9_]+$")
_VERSION_RE = re.compile(r"^\d+\.\d+\.\d+(?:-[A-Za-z0-9._-]+)?$")


# ---------------------------------------------------------------------------
# Filesystem helpers
# ---------------------------------------------------------------------------


def default_registry_root() -> Path:
    """Where the registry stores packages by default."""
    return Path.home() / ".aeros" / "registry"


def _validate_capability(cap: str) -> None:
    if not _CAP_NAME_RE.match(cap):
        raise HTTPException(
            status_code=400,
            detail=(
                f"invalid capability {cap!r}; expected lowercase namespace.name "
                "(e.g. 'manipulation.fold_and_pinch')"
            ),
        )


def _validate_version(ver: str) -> None:
    if not _VERSION_RE.match(ver):
        raise HTTPException(
            status_code=400,
            detail=(f"invalid version {ver!r}; expected semver (e.g. '1.0.0' or '1.2.3-rc1')"),
        )


def _capability_dir(root: Path, cap: str) -> Path:
    return root / cap


def _version_dir(root: Path, cap: str, ver: str) -> Path:
    return root / cap / ver


def _sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# FastAPI app factory
# ---------------------------------------------------------------------------


def create_app(*, root_dir: Path | None = None) -> FastAPI:
    """Build the registry FastAPI app rooted at *root_dir*.

    Created via a factory so tests can spin up isolated storage in a
    tmp_path without touching the real ``~/.aeros/registry/``.
    """
    root = (root_dir or default_registry_root()).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    app = FastAPI(
        title="AEROS Marketplace Registry",
        description="Local-fs registry for ECM packages.",
        version="0.1.0",
    )
    app.state.registry_root = root

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        return {
            "ok": True,
            "registry_root": str(root),
            "served_at": datetime.now(UTC).isoformat(),
        }

    @app.get("/capabilities")
    async def list_capabilities() -> dict[str, Any]:
        caps: dict[str, list[str]] = {}
        if not root.is_dir():
            return {"capabilities": caps}
        for cap_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            versions = sorted(v.name for v in cap_dir.iterdir() if v.is_dir())
            if versions:
                caps[cap_dir.name] = versions
        return {"capabilities": caps}

    @app.get("/capabilities/{cap}/versions")
    async def list_versions(cap: str) -> dict[str, Any]:
        _validate_capability(cap)
        cap_dir = _capability_dir(root, cap)
        if not cap_dir.is_dir():
            raise HTTPException(status_code=404, detail=f"capability {cap!r} not found")
        versions = sorted(v.name for v in cap_dir.iterdir() if v.is_dir())
        return {"capability": cap, "versions": versions}

    @app.get("/capabilities/{cap}/{ver}/manifest")
    async def get_manifest(cap: str, ver: str) -> JSONResponse:
        _validate_capability(cap)
        _validate_version(ver)
        manifest_path = _version_dir(root, cap, ver) / "manifest.json"
        if not manifest_path.is_file():
            raise HTTPException(status_code=404, detail="manifest not found")
        return JSONResponse(json.loads(manifest_path.read_text(encoding="utf-8")))

    @app.get("/capabilities/{cap}/{ver}/aecm")
    async def fetch_aecm(cap: str, ver: str) -> FileResponse:
        _validate_capability(cap)
        _validate_version(ver)
        aecm = _version_dir(root, cap, ver) / "package.aecm"
        if not aecm.is_file():
            raise HTTPException(status_code=404, detail="aecm not found")
        return FileResponse(aecm, media_type="application/octet-stream")

    @app.get("/capabilities/{cap}/{ver}/sig")
    async def fetch_sig(cap: str, ver: str) -> FileResponse:
        _validate_capability(cap)
        _validate_version(ver)
        sig = _version_dir(root, cap, ver) / "package.aecm.sig"
        if not sig.is_file():
            raise HTTPException(status_code=404, detail="signature not found")
        return FileResponse(sig, media_type="application/json")

    @app.post("/publish")
    async def publish(
        capability: str = Form(...),
        version: str = Form(...),
        publisher: str = Form("anonymous"),
        aecm: UploadFile = File(...),
        sig: UploadFile | None = File(None),
    ) -> JSONResponse:
        # Starlette spools each UploadFile to a SpooledTemporaryFile (which
        # rolls over to disk past 1MiB), so we must close them on every
        # path — including validation errors raised before we read — or
        # /tmp accumulates files until the process exits.
        try:
            _validate_capability(capability)
            _validate_version(version)

            target_dir = _version_dir(root, capability, version)
            if target_dir.is_dir() and (target_dir / "package.aecm").is_file():
                raise HTTPException(
                    status_code=409,
                    detail=(
                        f"{capability}@{version} already published; "
                        "publishing twice is not allowed (immutable registry)."
                    ),
                )
            target_dir.mkdir(parents=True, exist_ok=True)

            aecm_path = target_dir / "package.aecm"
            with aecm_path.open("wb") as f:
                while chunk := await aecm.read(65536):
                    f.write(chunk)

            signed = False
            if sig is not None:
                sig_path = target_dir / "package.aecm.sig"
                with sig_path.open("wb") as f:
                    while chunk := await sig.read(65536):
                        f.write(chunk)
                signed = True

            manifest: dict[str, Any] = {
                "capability": capability,
                "version": version,
                "publisher": publisher,
                "published_at": datetime.now(UTC).isoformat(),
                "aecm_sha256": _sha256_of(aecm_path),
                "signed": signed,
                "schema_version": "v1",
            }
            (target_dir / "manifest.json").write_text(
                json.dumps(manifest, indent=2, sort_keys=True),
                encoding="utf-8",
            )
            logger.info(
                "registry: published %s@%s by %s (signed=%s, sha256=%s)",
                capability,
                version,
                publisher,
                signed,
                manifest["aecm_sha256"][:16],
            )
            return JSONResponse(
                status_code=201,
                content=manifest,
                headers={"Location": f"/capabilities/{capability}/{version}/manifest"},
            )
        finally:
            await aecm.close()
            if sig is not None:
                await sig.close()

    return app


# ---------------------------------------------------------------------------
# uvicorn entrypoint (CLI uses this)
# ---------------------------------------------------------------------------


def serve(*, host: str, port: int, root_dir: Path | None = None) -> None:  # pragma: no cover
    """Run the server with uvicorn. Exposed for ``aeros marketplace serve``.

    Pragma'd out of coverage because the assertion happens at HTTP
    layer, exercised by integration tests through ASGITransport
    instead of a real socket.
    """
    import uvicorn

    app = create_app(root_dir=root_dir)
    uvicorn.run(app, host=host, port=port, log_level="info")
