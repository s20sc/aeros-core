"""Tests for `aeros ecm publish` / `aeros ecm fetch` CLI commands.

The CLI talks to the registry over HTTP (httpx). Tests spin up the
FastAPI app via uvicorn-on-loopback so a real socket round-trip
exercises the full pipeline (multipart upload → filesystem write →
GET → byte-identical bytes back).
"""

from __future__ import annotations

import argparse
import json
import socket
import threading
import time
from pathlib import Path

import pytest
import uvicorn

from aeros.cli.ecm import (
    ECM_PACKAGE_EXT,
    cmd_fetch,
    cmd_package,
    cmd_publish,
)
from aeros.marketplace.registry_server import create_app


def _ns(**kwargs) -> argparse.Namespace:
    return argparse.Namespace(**kwargs)


def _make_aecm(tmp_path: Path) -> Path:
    """Build a real .aecm via cmd_package so the manifest is well-formed."""
    src = tmp_path / "src_ecm"
    src.mkdir()
    manifest = {
        "capability": "manipulation.fold_and_pinch",
        "ecm_name": "DumplingECM",
        "contract_version": "1.0.0",
        "description": "test",
    }
    (src / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (src / "ecm.py").write_text("# stub\n", encoding="utf-8")
    cmd_package(_ns(source=str(src), output_dir=str(tmp_path)))
    return next(tmp_path.glob(f"*{ECM_PACKAGE_EXT}"))


# ---------------------------------------------------------------------------
# Live uvicorn fixture — spins up a server on a free port for the test
# ---------------------------------------------------------------------------


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture
def live_registry(tmp_path: Path):
    """Spin up the registry on 127.0.0.1:<free_port> with a tmp registry root.

    Yields ``(url, root_dir)``. Tears the server down on test exit.
    """
    root = tmp_path / "registry"
    root.mkdir()
    port = _free_port()
    app = create_app(root_dir=root)
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    # Wait for the socket to become reachable.
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.connect(("127.0.0.1", port))
                break
            except OSError:
                time.sleep(0.05)
    else:  # pragma: no cover — server didn't come up in 5s
        pytest.fail("registry server failed to start within 5s")

    try:
        yield (f"http://127.0.0.1:{port}", root)
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)


# ---------------------------------------------------------------------------
# CLI round-trip: publish → fetch → bytes match
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_publish_and_fetch_round_trip(tmp_path: Path, live_registry) -> None:
    url, root = live_registry
    archive = _make_aecm(tmp_path)
    original_bytes = archive.read_bytes()

    rc = cmd_publish(
        _ns(
            package=str(archive),
            registry=url,
            capability=None,
            version=None,
            publisher="testdev",
            sig_path=None,
        )
    )
    assert rc == 0
    # Server-side filesystem now has the archive.
    stored = root / "manipulation.fold_and_pinch" / "1.0.0" / "package.aecm"
    assert stored.is_file()
    assert stored.read_bytes() == original_bytes

    # Fetch into a separate dir; bytes must match.
    out_dir = tmp_path / "fetched"
    rc = cmd_fetch(
        _ns(
            spec="manipulation.fold_and_pinch@1.0.0",
            registry=url,
            out_dir=str(out_dir),
        )
    )
    assert rc == 0
    fetched = out_dir / "manipulation_fold_and_pinch-1.0.0.aecm"
    assert fetched.is_file()
    assert fetched.read_bytes() == original_bytes


@pytest.mark.asyncio
async def test_publish_with_signature_round_trip(tmp_path: Path, live_registry) -> None:
    url, root = live_registry
    archive = _make_aecm(tmp_path)
    sig_path = archive.with_suffix(archive.suffix + ".sig")
    sig_bytes = b'{"schema_version":"v1","algorithm":"ed25519","signature":"deadbeef"}'
    sig_path.write_bytes(sig_bytes)

    rc = cmd_publish(
        _ns(
            package=str(archive),
            registry=url,
            capability=None,
            version=None,
            publisher="testdev",
            sig_path=str(sig_path),
        )
    )
    assert rc == 0
    stored_sig = root / "manipulation.fold_and_pinch" / "1.0.0" / "package.aecm.sig"
    assert stored_sig.read_bytes() == sig_bytes

    out_dir = tmp_path / "fetched"
    rc = cmd_fetch(
        _ns(
            spec="manipulation.fold_and_pinch@1.0.0",
            registry=url,
            out_dir=str(out_dir),
        )
    )
    assert rc == 0
    fetched_sig = out_dir / "manipulation_fold_and_pinch-1.0.0.aecm.sig"
    assert fetched_sig.is_file()
    assert fetched_sig.read_bytes() == sig_bytes


@pytest.mark.asyncio
async def test_fetch_unknown_capability_exits_4(tmp_path: Path, live_registry) -> None:
    url, _ = live_registry
    rc = cmd_fetch(
        _ns(
            spec="never.published@1.0.0",
            registry=url,
            out_dir=str(tmp_path / "out"),
        )
    )
    assert rc == 4


@pytest.mark.asyncio
async def test_publish_rejects_duplicate_version_with_409(tmp_path: Path, live_registry) -> None:
    url, _ = live_registry
    archive = _make_aecm(tmp_path)

    rc = cmd_publish(
        _ns(
            package=str(archive),
            registry=url,
            capability=None,
            version=None,
            publisher="testdev",
            sig_path=None,
        )
    )
    assert rc == 0

    rc = cmd_publish(
        _ns(
            package=str(archive),
            registry=url,
            capability=None,
            version=None,
            publisher="testdev",
            sig_path=None,
        )
    )
    assert rc == 4


@pytest.mark.asyncio
async def test_fetch_invalid_spec_exits_2(tmp_path: Path, live_registry) -> None:
    url, _ = live_registry
    rc = cmd_fetch(
        _ns(
            spec="no-at-sign-here",
            registry=url,
            out_dir=str(tmp_path / "out"),
        )
    )
    assert rc == 2


def test_publish_rejects_missing_archive(tmp_path: Path) -> None:
    """No live server needed — argparse-level check."""
    rc = cmd_publish(
        _ns(
            package=str(tmp_path / "does_not_exist.aecm"),
            registry="http://127.0.0.1:1",
            capability="x.y",
            version="1.0.0",
            publisher="testdev",
            sig_path=None,
        )
    )
    assert rc == 2
