"""Lazy YOLOX-tiny ONNX weights download with SHA-256 pin.

The weights are not vendored into the repo or the ``aeros`` wheel.
Two paths produce a usable file:

1. **bridge-sim Docker image** — the Dockerfile bakes the weights at
   build time into ``/opt/aeros/weights/yolox_tiny.onnx`` and sets
   ``AEROS_PERCEPTION_WEIGHTS_DIR=/opt/aeros/weights`` so the demo
   never depends on outbound network.

2. **dev install** (``pip install aeros[perception]``) — first call
   to :func:`get_weights_path` lazily downloads from the Megvii
   GitHub release into ``$AEROS_PERCEPTION_WEIGHTS_DIR`` (default
   ``~/.cache/aeros/perception``). Subsequent calls reuse the
   cached file. SHA-256 is verified on every call so a corrupt
   download is rejected.

If Megvii ever rotates the URL or the release asset, the download
fails and the caller (``YoloxTinyDetector``) raises
``PerceptionFallback("weights_missing")`` or
``PerceptionFallback("weights_corrupt")``. ECM v2 then falls back to
v1 and the audit chain records the reason.
"""

from __future__ import annotations

import hashlib
import logging
import os
import urllib.request
from pathlib import Path

from aeros.perception.fallback import PerceptionFallback

logger = logging.getLogger(__name__)


# Pinned upstream — Megvii YOLOX 0.1.1rc0 release.
# Source: https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0
# License: Apache-2.0 (see NOTICE).
WEIGHTS_FILENAME = "yolox_tiny.onnx"
WEIGHTS_URL = (
    "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.onnx"
)
WEIGHTS_SHA256 = "427cc366d34e27ff7a03e2899b5e3671425c262ea2291f88bb942bc1cc70b0f7"
WEIGHTS_SIZE_BYTES = 20_894_239  # for sanity-check on partial downloads

# Pinned input geometry — ECM v2 only uses the tiny model. If a future
# variant lands, that becomes a separate weights record + SHA pin.
INPUT_HEIGHT = 416
INPUT_WIDTH = 416


def default_weights_dir() -> Path:
    """Resolve the cache dir (env var → XDG default)."""
    env_dir = os.environ.get("AEROS_PERCEPTION_WEIGHTS_DIR")
    if env_dir:
        return Path(env_dir)
    return Path.home() / ".cache" / "aeros" / "perception"


def _sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_weights_path(*, allow_download: bool = True) -> Path:
    """Return the local path to the YOLOX-tiny ONNX file.

    If the file is missing and ``allow_download`` is True, the
    function downloads from :data:`WEIGHTS_URL` and verifies SHA-256.
    If ``allow_download`` is False, a missing file raises
    ``PerceptionFallback("weights_missing")``.

    Always re-verifies SHA-256 of an existing cached file. A corrupt
    cache is reported as ``PerceptionFallback("weights_corrupt")`` —
    the caller is responsible for deciding whether to clear it.
    """
    target_dir = default_weights_dir()
    target_path = target_dir / WEIGHTS_FILENAME

    if target_path.is_file():
        digest = _sha256_of(target_path)
        if digest == WEIGHTS_SHA256:
            return target_path
        if not allow_download:
            raise PerceptionFallback(
                "weights_corrupt",
                f"sha256 mismatch at {target_path}: got {digest}, want {WEIGHTS_SHA256}",
            )
        logger.warning(
            "perception weights at %s have wrong SHA-256 (%s); re-downloading",
            target_path,
            digest,
        )
        target_path.unlink(missing_ok=True)

    if not allow_download:
        raise PerceptionFallback(
            "weights_missing",
            f"no file at {target_path}; set AEROS_PERCEPTION_WEIGHTS_DIR or allow lazy download",
        )

    target_dir.mkdir(parents=True, exist_ok=True)
    logger.info(
        "perception: downloading YOLOX-tiny weights (%.1f MB) from %s",
        WEIGHTS_SIZE_BYTES / 1e6,
        WEIGHTS_URL,
    )
    try:
        # Stream to a tempfile alongside the target so a partial
        # download cannot leave a half-written file in the cache.
        tmp_path = target_path.with_suffix(target_path.suffix + ".part")
        with urllib.request.urlopen(WEIGHTS_URL, timeout=120) as resp:  # noqa: S310
            with tmp_path.open("wb") as out:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    out.write(chunk)
        digest = _sha256_of(tmp_path)
        if digest != WEIGHTS_SHA256:
            tmp_path.unlink(missing_ok=True)
            raise PerceptionFallback(
                "weights_corrupt",
                f"downloaded sha256 {digest} != expected {WEIGHTS_SHA256}",
            )
        tmp_path.replace(target_path)
    except PerceptionFallback:
        raise
    except Exception as exc:  # noqa: BLE001 — wrap network/IO errors uniformly
        raise PerceptionFallback(
            "weights_missing",
            f"download from {WEIGHTS_URL} failed: {type(exc).__name__}: {exc}",
        ) from exc

    return target_path
