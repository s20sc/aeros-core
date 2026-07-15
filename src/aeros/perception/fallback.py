"""PerceptionFallback — signals the v2 detector pipeline cannot complete."""

from __future__ import annotations


class PerceptionFallback(Exception):
    """v2 perception cannot complete; the v1 placeholder should run instead.

    Distinct from ``RuntimeError`` so the ECM dispatcher can match on
    type without overcatching unrelated runtime errors. The ``reason``
    string is one of :data:`PerceptionFallback.KNOWN_REASONS` and ends
    up in the bridge audit trail (``fallback_reason`` on the response).

    Adding a new reason: extend :data:`KNOWN_REASONS`. The audit
    consumer treats unknown reasons as opaque strings, so this is
    additive — old reasons stay forever even if the detector changes.
    """

    KNOWN_REASONS: frozenset[str] = frozenset(
        {
            # Setup-side failures (before any inference happens).
            "weights_missing",
            "weights_corrupt",
            "model_load_failed",
            "render_failed",
            "no_renderer",
            # Optional-extras missing entirely (numpy / onnx / cv2).
            # Mirrors the manipulation-side ``missing_dependency`` so a
            # ``[bridge,mcp,providers]``-only install routes cleanly to
            # v1 instead of crashing on first /api/intent.
            "missing_dependency",
            # Inference-side failures.
            "inference_failed",
            "no_detection",
            "class_missing",
            "depth_unavailable",
            "timeout",
        }
    )

    def __init__(self, reason: str, detail: str = "") -> None:
        msg = f"{reason}: {detail}" if detail else reason
        super().__init__(msg)
        self.reason = reason
        self.detail = detail
