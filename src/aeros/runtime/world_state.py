"""Thread-safe world state with change subscriptions."""

import threading
from collections.abc import Callable
from typing import Any

from aeros.interfaces import WorldState as ABCWorldState


class WorldStateStore(ABCWorldState):
    """In-memory world state with locking and subscribers."""

    def __init__(self) -> None:
        self._state: dict[str, Any] = {}
        self._lock = threading.RLock()
        self._subscribers: dict[str, list[Callable[[str, Any, Any], None]]] = {}

    def get(self, key: str) -> Any:
        with self._lock:
            return self._state.get(key)

    def update(self, key: str, value: Any) -> None:
        with self._lock:
            old = self._state.get(key)
            self._state[key] = value
            if old != value and key in self._subscribers:
                for cb in self._subscribers[key]:
                    cb(key, old, value)

    def subscribe(self, key: str, callback: Callable[[str, Any, Any], None]) -> None:
        with self._lock:
            if key not in self._subscribers:
                self._subscribers[key] = []
            self._subscribers[key].append(callback)

    def snapshot(self) -> dict[str, Any]:
        """Return a copy of the entire world state."""
        with self._lock:
            return dict(self._state)
