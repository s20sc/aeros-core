"""Lazy weights resolution + SHA-256 verification."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from unittest import mock

import pytest

from aeros.perception import PerceptionFallback
from aeros.perception import weights as weights_mod


@pytest.fixture()
def temp_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("AEROS_PERCEPTION_WEIGHTS_DIR", str(tmp_path))
    return tmp_path


def _write_with_correct_sha(target: Path) -> None:
    """Write a tiny file whose SHA-256 we mock as the canonical pin."""
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"fake yolox weights for testing")


def test_default_dir_honours_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AEROS_PERCEPTION_WEIGHTS_DIR", "/tmp/weights-test")
    assert weights_mod.default_weights_dir() == Path("/tmp/weights-test")


def test_default_dir_falls_back_to_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AEROS_PERCEPTION_WEIGHTS_DIR", raising=False)
    assert weights_mod.default_weights_dir() == Path.home() / ".cache" / "aeros" / "perception"


def test_get_weights_path_returns_existing_valid_file(
    temp_cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = temp_cache / weights_mod.WEIGHTS_FILENAME
    _write_with_correct_sha(target)
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    monkeypatch.setattr(weights_mod, "WEIGHTS_SHA256", digest)
    out = weights_mod.get_weights_path(allow_download=False)
    assert out == target


def test_get_weights_path_corrupt_no_download(
    temp_cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = temp_cache / weights_mod.WEIGHTS_FILENAME
    _write_with_correct_sha(target)
    monkeypatch.setattr(weights_mod, "WEIGHTS_SHA256", "0" * 64)
    with pytest.raises(PerceptionFallback) as exc:
        weights_mod.get_weights_path(allow_download=False)
    assert exc.value.reason == "weights_corrupt"


def test_get_weights_path_missing_no_download(temp_cache: Path) -> None:
    with pytest.raises(PerceptionFallback) as exc:
        weights_mod.get_weights_path(allow_download=False)
    assert exc.value.reason == "weights_missing"


def test_get_weights_path_download_replaces_corrupt_cache(
    temp_cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A corrupt cache + allow_download=True triggers re-download."""
    target = temp_cache / weights_mod.WEIGHTS_FILENAME
    target.write_bytes(b"old corrupt content")

    fake_payload = b"freshly downloaded yolox weights bytes"
    fake_sha = hashlib.sha256(fake_payload).hexdigest()
    monkeypatch.setattr(weights_mod, "WEIGHTS_SHA256", fake_sha)

    class FakeResponse:
        def __init__(self, payload: bytes) -> None:
            self._buf = payload

        def read(self, n: int) -> bytes:
            chunk = self._buf[:n]
            self._buf = self._buf[n:]
            return chunk

        def __enter__(self) -> FakeResponse:  # noqa: D401
            return self

        def __exit__(self, *_: object) -> None:
            return None

    with mock.patch.object(
        weights_mod.urllib.request, "urlopen", return_value=FakeResponse(fake_payload)
    ):
        out = weights_mod.get_weights_path(allow_download=True)
    assert out == target
    assert target.read_bytes() == fake_payload


def test_get_weights_path_download_sha_mismatch_raises(
    temp_cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A successful download with wrong SHA fails closed (corrupt)."""

    class FakeResponse:
        def __init__(self, payload: bytes) -> None:
            self._buf = payload

        def read(self, n: int) -> bytes:
            chunk = self._buf[:n]
            self._buf = self._buf[n:]
            return chunk

        def __enter__(self) -> FakeResponse:
            return self

        def __exit__(self, *_: object) -> None:
            return None

    payload = b"wrong content"
    with mock.patch.object(
        weights_mod.urllib.request, "urlopen", return_value=FakeResponse(payload)
    ):
        with pytest.raises(PerceptionFallback) as exc:
            weights_mod.get_weights_path(allow_download=True)
    assert exc.value.reason == "weights_corrupt"
    # Cache file removed so subsequent calls don't see a stale partial.
    assert not (temp_cache / weights_mod.WEIGHTS_FILENAME).exists()


def test_get_weights_path_download_network_error_raises(
    temp_cache: Path,
) -> None:
    """A urlopen exception is surfaced as PerceptionFallback("weights_missing")."""

    def _boom(*args: object, **kwargs: object) -> None:
        raise OSError("network down")

    with mock.patch.object(weights_mod.urllib.request, "urlopen", side_effect=_boom):
        with pytest.raises(PerceptionFallback) as exc:
            weights_mod.get_weights_path(allow_download=True)
    assert exc.value.reason == "weights_missing"
