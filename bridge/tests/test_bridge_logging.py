from __future__ import annotations

import json as _json
import logging
from logging.handlers import RotatingFileHandler


def test_bridge_logging_uses_bounded_rotating_file(tmp_path, monkeypatch):
    import bridge.app.main as main_mod

    root = logging.getLogger()
    handlers_before = list(root.handlers)
    log_path = tmp_path / "aeros-bridge.log"
    monkeypatch.setattr(main_mod, "BRIDGE_LOG_FILE", log_path)
    monkeypatch.setenv("AEROS_LOG_FORMAT", "text")

    try:
        main_mod._configure_logging()

        handlers = [
            handler
            for handler in root.handlers
            if isinstance(handler, RotatingFileHandler)
            and handler.baseFilename == str(log_path.resolve())
        ]
        assert len(handlers) == 1
        assert handlers[0].maxBytes == 10 * 1024 * 1024
        assert handlers[0].backupCount == 3

        logging.getLogger("bridge.app.main").info("rotation test line")
        handlers[0].flush()
        assert "rotation test line" in log_path.read_text(encoding="utf-8")
    finally:
        for handler in list(root.handlers):
            if handler not in handlers_before:
                root.removeHandler(handler)
                handler.close()


def test_bridge_logging_json_format(tmp_path, monkeypatch):
    """Default log format is JSON with structured fields."""
    import bridge.app.main as main_mod

    root = logging.getLogger()
    handlers_before = list(root.handlers)
    log_path = tmp_path / "aeros-bridge.json.log"
    monkeypatch.setattr(main_mod, "BRIDGE_LOG_FILE", log_path)
    monkeypatch.setenv("AEROS_LOG_FORMAT", "json")

    try:
        main_mod._configure_logging()

        handlers = [
            h
            for h in root.handlers
            if isinstance(h, RotatingFileHandler)
            and h.baseFilename == str(log_path.resolve())
        ]
        assert len(handlers) == 1
        assert isinstance(handlers[0].formatter, main_mod._JsonFormatter)

        logging.getLogger("bridge.app.main").info("json test line")
        handlers[0].flush()

        content = log_path.read_text(encoding="utf-8").strip()
        assert content  # not empty
        parsed = _json.loads(content)
        assert parsed["level"] == "INFO"
        assert parsed["logger"] == "bridge.app.main"
        assert parsed["message"] == "json test line"
        assert "timestamp" in parsed
    finally:
        for handler in list(root.handlers):
            if handler not in handlers_before:
                root.removeHandler(handler)
                handler.close()
