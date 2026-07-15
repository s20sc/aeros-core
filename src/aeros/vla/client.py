"""HTTP client the VLA-ECM skill uses to reach the inference sidecar.

The skill never imports a backend. It builds an observation, calls
:meth:`VLASidecarClient.infer`, and gets back an action chunk — the model
runs in a different process behind the URL. RGB frames are base64-encoded raw
bytes plus a shape so a numpy image survives the JSON hop; proprio is plain
JSON.
"""

from __future__ import annotations

import base64
from typing import Any

import requests


def encode_observation(observation: dict[str, Any]) -> dict[str, Any]:
    """Return a JSON-safe copy of ``observation``, base64-encoding any rgb array."""
    payload: dict[str, Any] = {k: v for k, v in observation.items() if k != "rgb"}
    rgb = observation.get("rgb")
    if rgb is not None:
        import numpy as np

        arr = np.ascontiguousarray(np.asarray(rgb, dtype=np.uint8))
        payload["rgb_b64"] = base64.b64encode(arr.tobytes()).decode("ascii")
        payload["rgb_shape"] = list(arr.shape)
    # camera_info carries numpy arrays — drop it from the wire payload; the
    # sidecar policies operate on the pixel grid, not the intrinsics.
    payload.pop("camera_info", None)
    return payload


def decode_rgb(observation: dict[str, Any]) -> Any | None:
    """Reconstruct an ``(H,W,3)`` uint8 array from a wire observation, or None."""
    b64 = observation.get("rgb_b64")
    shape = observation.get("rgb_shape")
    if b64 is None or shape is None:
        return observation.get("rgb")
    import numpy as np

    raw = base64.b64decode(b64)
    return np.frombuffer(raw, dtype=np.uint8).reshape(tuple(int(s) for s in shape))


class VLASidecarClient:
    """Thin synchronous client for the inference sidecar's ``/infer`` endpoint."""

    def __init__(self, base_url: str, *, timeout_s: float = 30.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = float(timeout_s)

    def health(self) -> dict[str, Any]:
        resp = requests.get(f"{self.base_url}/healthz", timeout=self.timeout_s)
        resp.raise_for_status()
        payload: dict[str, Any] = resp.json()
        return payload

    def infer(self, observation: dict[str, Any]) -> dict[str, Any]:
        """POST an observation, return the action chunk (with the server pid)."""
        resp = requests.post(
            f"{self.base_url}/infer",
            json=encode_observation(observation),
            timeout=self.timeout_s,
        )
        resp.raise_for_status()
        chunk: dict[str, Any] = resp.json()
        return chunk
