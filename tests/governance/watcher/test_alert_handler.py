"""Tests for AlertHandler: routing, recording, and AuditLogger integration."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from aeros.governance.types import Severity, WatcherAlert
from aeros.governance.watcher.engine import AlertHandler

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _alert(severity: Severity, alert_id: str = "aid") -> WatcherAlert:
    """Build a minimal WatcherAlert with the given severity."""
    return WatcherAlert(
        alert_id=alert_id,
        watcher_id="test_watcher",
        severity=severity,
        message=f"test {severity.value} alert",
    )


# ---------------------------------------------------------------------------
# AlertHandler tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_handler_records_info_alert() -> None:
    """INFO alert is recorded and retrievable via get_alerts()."""
    handler = AlertHandler()
    alert = _alert(Severity.INFO, "id-info")
    await handler.handle(alert)
    alerts = handler.get_alerts()
    assert len(alerts) == 1
    assert alerts[0].alert_id == "id-info"
    assert alerts[0].severity == Severity.INFO


@pytest.mark.asyncio
async def test_handler_records_warning_alert() -> None:
    """WARNING alert is recorded correctly."""
    handler = AlertHandler()
    alert = _alert(Severity.WARNING, "id-warn")
    await handler.handle(alert)
    assert len(handler.get_alerts()) == 1
    assert handler.get_alerts()[0].severity == Severity.WARNING


@pytest.mark.asyncio
async def test_handler_records_critical_alert() -> None:
    """CRITICAL alert is recorded and marked via get_alerts()."""
    handler = AlertHandler()
    alert = _alert(Severity.CRITICAL, "id-crit")
    await handler.handle(alert)
    alerts = handler.get_alerts()
    assert len(alerts) == 1
    assert alerts[0].severity == Severity.CRITICAL


@pytest.mark.asyncio
async def test_handler_records_error_alert() -> None:
    """ERROR severity alert is also handled without raising."""
    handler = AlertHandler()
    alert = _alert(Severity.ERROR, "id-error")
    await handler.handle(alert)
    assert len(handler.get_alerts()) == 1


@pytest.mark.asyncio
async def test_get_alerts_returns_all_accumulated() -> None:
    """get_alerts() accumulates all alerts across multiple handle() calls."""
    handler = AlertHandler()
    for i, sev in enumerate([Severity.INFO, Severity.WARNING, Severity.CRITICAL]):
        await handler.handle(_alert(sev, f"aid-{i}"))
    alerts = handler.get_alerts()
    assert len(alerts) == 3
    severities = {a.severity for a in alerts}
    assert severities == {Severity.INFO, Severity.WARNING, Severity.CRITICAL}


@pytest.mark.asyncio
async def test_get_alerts_returns_copy() -> None:
    """Mutating the returned list does not affect internal state."""
    handler = AlertHandler()
    await handler.handle(_alert(Severity.INFO))
    returned = handler.get_alerts()
    returned.clear()
    assert len(handler.get_alerts()) == 1


@pytest.mark.asyncio
async def test_handler_calls_audit_logger_on_alert() -> None:
    """When audit_logger is provided, log_watcher_alert() is called per alert."""
    mock_logger = MagicMock()
    mock_logger.log_watcher_alert = AsyncMock(return_value=None)

    handler = AlertHandler(audit_logger=mock_logger)
    alert = _alert(Severity.WARNING)
    await handler.handle(alert)

    mock_logger.log_watcher_alert.assert_awaited_once_with(alert)


@pytest.mark.asyncio
async def test_handler_calls_audit_logger_for_each_alert() -> None:
    """audit_logger.log_watcher_alert() is invoked once per handled alert."""
    mock_logger = MagicMock()
    mock_logger.log_watcher_alert = AsyncMock(return_value=None)

    handler = AlertHandler(audit_logger=mock_logger)
    for i in range(3):
        await handler.handle(_alert(Severity.INFO, f"aid-{i}"))

    assert mock_logger.log_watcher_alert.await_count == 3


@pytest.mark.asyncio
async def test_handler_without_audit_logger_does_not_raise() -> None:
    """AlertHandler without an audit logger works silently for all severities."""
    handler = AlertHandler(audit_logger=None)
    for sev in Severity:
        await handler.handle(_alert(sev))
    assert len(handler.get_alerts()) == len(list(Severity))
