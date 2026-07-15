"""ECM registry: tracks installed/active ECMs."""

from aeros.interfaces import ECMBase


class ECMRegistry:
    """Central registry for ECM instances."""

    def __init__(self) -> None:
        self._ecms: dict[str, ECMBase] = {}
        self._active: set[str] = set()

    def register(self, ecm_id: str, instance: ECMBase) -> None:
        """Register an ECM instance."""
        self._ecms[ecm_id] = instance

    def activate(self, ecm_id: str) -> None:
        """Activate an ECM."""
        if ecm_id not in self._ecms:
            raise KeyError(f"ECM {ecm_id} not registered")
        self._ecms[ecm_id].activate()
        self._active.add(ecm_id)

    def deactivate(self, ecm_id: str) -> None:
        """Deactivate an ECM."""
        if ecm_id in self._active:
            self._ecms[ecm_id].deactivate()
            self._active.discard(ecm_id)

    def list_active(self) -> list[str]:
        """List active ECM IDs."""
        return list(self._active)

    def get(self, ecm_id: str) -> ECMBase | None:
        """Get an ECM instance by ID."""
        return self._ecms.get(ecm_id)
