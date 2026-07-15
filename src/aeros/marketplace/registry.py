"""ECM Registry — publish, search, and retrieve ECM packages.

Provides an abstract storage interface and an in-memory implementation
suitable for tests and single-node deployments.
"""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from dataclasses import replace

from aeros.marketplace.models import ECMPackage, SearchQuery, SearchResult


def _semver_key(version: str) -> tuple[int, ...]:
    """Parse a semver string into a tuple of ints for sorting."""
    parts = version.lstrip("v").split(".")
    result = []
    for part in parts:
        digits = "".join(c for c in part if c.isdigit())
        result.append(int(digits) if digits else 0)
    return tuple(result)


class RegistryStorage(ABC):
    """Abstract persistence layer for the ECM registry.

    Concrete implementations may target an in-memory dict, a SQL database,
    an S3-backed object store, etc.
    """

    @abstractmethod
    def put(self, package: ECMPackage) -> None:
        """Persist or overwrite a package record."""
        raise NotImplementedError

    @abstractmethod
    def get(self, package_id: str, version: str | None = None) -> ECMPackage | None:
        """Return a package by id (and optionally version), or None if absent."""
        raise NotImplementedError

    @abstractmethod
    def delete(self, package_id: str, version: str) -> bool:
        """Remove a specific package version; return True if it existed."""
        raise NotImplementedError

    @abstractmethod
    def list_all(self) -> list[ECMPackage]:
        """Return every non-yanked package currently in storage."""
        raise NotImplementedError


class InMemoryRegistry(RegistryStorage):
    """Thread-safe in-memory registry for testing and local development.

    Keyed by (package_id, version) tuples.
    """

    def __init__(self) -> None:
        # Maps (package_id, version) -> ECMPackage
        self._store: dict[tuple[str, str], ECMPackage] = {}
        self._lock = threading.Lock()

    def put(self, package: ECMPackage) -> None:
        """Store package; replaces any existing record with same id+version."""
        with self._lock:
            self._store[(package.package_id, package.version)] = package

    def get(self, package_id: str, version: str | None = None) -> ECMPackage | None:
        """Return a package by id, optionally filtering by version.

        When version is omitted, returns the latest non-yanked version by semver.
        """
        with self._lock:
            if version is not None:
                return self._store.get((package_id, version))
            # Find latest non-yanked version for this package_id
            candidates = [
                pkg for (pid, _), pkg in self._store.items() if pid == package_id and not pkg.yanked
            ]
            if not candidates:
                return None
            return max(candidates, key=lambda p: _semver_key(p.version))

    def delete(self, package_id: str, version: str) -> bool:
        """Remove the (package_id, version) entry; return True if it existed."""
        with self._lock:
            key = (package_id, version)
            if key in self._store:
                del self._store[key]
                return True
            return False

    def list_all(self) -> list[ECMPackage]:
        """Return all packages that have not been yanked."""
        with self._lock:
            return [pkg for pkg in self._store.values() if not pkg.yanked]


class DuplicateVersionError(Exception):
    """Raised when publishing a version that already exists with a different checksum."""


class ECMRegistry:
    """High-level facade over RegistryStorage exposing publish / search / get.

    This is the primary entry point for marketplace clients.
    """

    def __init__(self, storage: RegistryStorage | None = None) -> None:
        self._storage: RegistryStorage = storage or InMemoryRegistry()

    def publish(self, package: ECMPackage) -> ECMPackage:
        """Publish a new package (or a new version of an existing package).

        Rejects a duplicate (package_id, version) if the checksum differs.
        Returns the stored record.
        """
        existing = self._storage.get(package.package_id, package.version)
        if existing is not None:
            if existing.checksum and package.checksum and existing.checksum != package.checksum:
                raise DuplicateVersionError(
                    f"Version {package.version} of {package.package_id} already exists "
                    f"with a different checksum."
                )
        self._storage.put(package)
        return package

    def yank(self, package_id: str, version: str) -> ECMPackage:
        """Mark a package version as yanked (no longer available for routing).

        Returns the updated package record.
        """
        pkg = self._storage.get(package_id, version)
        if pkg is None:
            raise KeyError(f"Package {package_id}@{version} not found.")
        yanked = replace(pkg, yanked=True)
        self._storage.put(yanked)
        return yanked

    def get(self, package_id: str, version: str | None = None) -> ECMPackage | None:
        """Retrieve a specific package, or the latest non-yanked version if version omitted."""
        return self._storage.get(package_id, version)

    def get_latest(self, package_id: str) -> ECMPackage | None:
        """Return the latest non-yanked version of a package."""
        return self._storage.get(package_id)

    def list_versions(self, package_id: str) -> list[str]:
        """Return all versions for a package sorted by semver ascending."""
        all_pkgs = self._storage.list_all()
        versions = [pkg.version for pkg in all_pkgs if pkg.package_id == package_id]
        return sorted(versions, key=_semver_key)

    def search(self, query: SearchQuery) -> SearchResult:
        """Execute a full-text + faceted search against the registry.

        Applies text, hardware, license, tier, and price filters.
        Returns a paginated SearchResult.
        """
        candidates = self._storage.list_all()

        # Text filter: match name or description (contract may contain description)
        if query.text:
            text_lower = query.text.lower()
            candidates = [
                pkg
                for pkg in candidates
                if (
                    text_lower in pkg.name.lower()
                    or text_lower in str(pkg.contract).lower()
                    or text_lower in pkg.package_id.lower()
                )
            ]

        # License filter
        if query.license is not None:
            candidates = [pkg for pkg in candidates if pkg.license == query.license]

        # Tier filter
        if query.tier is not None:
            candidates = [pkg for pkg in candidates if pkg.tier == query.tier]

        # Price filter
        if query.max_price is not None:
            candidates = [
                pkg for pkg in candidates if pkg.pricing.price_per_invocation <= query.max_price
            ]

        # Hardware filter
        if query.hardware_filter is not None:
            hw = query.hardware_filter
            filtered = []
            for pkg in candidates:
                req = pkg.hardware
                # Check robot model compatibility if both sides specify models
                if req.robot_models and hw.robot_models:
                    if not set(hw.robot_models).intersection(set(req.robot_models)):
                        continue
                # Check ros distro compatibility if both specified
                if req.ros_distro and hw.ros_distro and req.ros_distro != hw.ros_distro:
                    continue
                # Check actuator compatibility: filter's actuators must be superset
                # of package's required actuators (package req must be satisfied)
                if hw.actuators and req.actuators:
                    if not set(req.actuators).issubset(set(hw.actuators)):
                        continue
                # Check sensor compatibility: same logic as actuators
                if hw.sensors and req.sensors:
                    if not set(req.sensors).issubset(set(hw.sensors)):
                        continue
                filtered.append(pkg)
            candidates = filtered

        total = len(candidates)
        # Paginate
        start = (query.page - 1) * query.page_size
        end = start + query.page_size
        page_pkgs = candidates[start:end]

        return SearchResult(
            packages=tuple(page_pkgs),
            total=total,
            page=query.page,
            page_size=query.page_size,
        )
