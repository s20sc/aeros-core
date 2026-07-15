"""SemverEngine: Embodied Semver engine for ECM version management."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from aeros.governance.contracts.model import ECMContract

logger = logging.getLogger(__name__)

# Matches a single constraint token such as ">=1.2.0" or "<2.0.0"
_CONSTRAINT_RE = re.compile(r"^\s*(>=|<=|!=|>|<|==|~=)?\s*(\d+)\.(\d+)\.(\d+)\s*$")

_CPU_RANK = {"low": 1, "medium": 2, "high": 3}
_RISK_RANK = {"low": 1, "medium": 2, "high": 3, "critical": 4}


@dataclass(frozen=True, order=True)
class Version:
    """Parsed semantic version with major, minor, and patch components.

    Ordering is derived automatically from the field declaration order.
    """

    major: int
    minor: int
    patch: int

    def __str__(self) -> str:
        """Return canonical version string."""
        return f"{self.major}.{self.minor}.{self.patch}"


class SemverEngine:
    """Parses, compares, and suggests semantic versions for ECM contracts."""

    def parse(self, version_str: str) -> Version:
        """Parse "MAJOR.MINOR.PATCH" into a Version object."""
        parts = version_str.strip().split(".")
        if len(parts) != 3:
            raise ValueError(f"Invalid version string: '{version_str}'")
        try:
            major, minor, patch = (int(p) for p in parts)
        except ValueError as exc:
            raise ValueError(f"Non-integer version component in '{version_str}'") from exc
        return Version(major=major, minor=minor, patch=patch)

    def compare(self, a: Version, b: Version) -> int:
        """Compare two versions. Returns -1, 0, or 1 (a < b, a == b, a > b)."""
        if a < b:
            return -1
        if a > b:
            return 1
        return 0

    def matches_range(self, version: Version, range_str: str) -> bool:
        """Check if version satisfies every constraint in a comma-separated range string.

        Supported operators: >=, <=, >, <, ==, !=, ~= (compatible release).
        Example: ">=1.0.0, <2.0.0"
        """
        constraints = [c.strip() for c in range_str.split(",") if c.strip()]
        for constraint in constraints:
            if not self._matches_single(version, constraint):
                return False
        return True

    def _matches_single(self, version: Version, constraint: str) -> bool:
        """Evaluate one constraint token against a version."""
        m = _CONSTRAINT_RE.match(constraint)
        if not m:
            raise ValueError(f"Cannot parse constraint: '{constraint}'")
        op = m.group(1) or "=="
        target = Version(int(m.group(2)), int(m.group(3)), int(m.group(4)))
        cmp = self.compare(version, target)
        if op == ">=":
            return cmp >= 0
        if op == "<=":
            return cmp <= 0
        if op == ">":
            return cmp > 0
        if op == "<":
            return cmp < 0
        if op == "==":
            return cmp == 0
        if op == "~=":
            # Compatible release: ~=X.Y.Z means >=X.Y.Z, <X.(Y+1).0
            # The version must be >= target and < the next minor release.
            upper = Version(target.major, target.minor + 1, 0)
            return cmp >= 0 and version < upper
        if op == "!=":
            return cmp != 0
        raise ValueError(f"Unknown operator: '{op}'")

    def suggest_version(self, old: ECMContract, new: ECMContract) -> Version:
        """Suggest the appropriate next version based on the contract diff.

        Rules:
        - MAJOR: any skill removed from old, or breaking_changes added
        - MINOR: new skills added, or new outputs/inputs added
        - PATCH: everything else (resource/recovery/permission tweaks)
        """
        base = self.parse(old.version)

        old_skills = set(old.functional.skills)
        new_skills = set(new.functional.skills)

        removed_skills = old_skills - new_skills
        added_skills = new_skills - old_skills
        new_breaking = set(new.compatibility.breaking_changes) - set(
            old.compatibility.breaking_changes
        )

        if removed_skills or new_breaking:
            # Breaking change → bump major, reset minor and patch
            logger.debug(
                "suggest_version: major bump (removed=%s, breaking=%s)",
                removed_skills,
                new_breaking,
            )
            return Version(base.major + 1, 0, 0)

        old_outputs = set(old.functional.outputs)
        new_outputs = set(new.functional.outputs)
        old_inputs = set(old.functional.inputs)
        new_inputs = set(new.functional.inputs)

        if added_skills or (new_outputs - old_outputs) or (new_inputs - old_inputs):
            # Additive change → bump minor, reset patch
            logger.debug("suggest_version: minor bump (added_skills=%s)", added_skills)
            return Version(base.major, base.minor + 1, 0)

        # No structural change → patch bump
        logger.debug("suggest_version: patch bump")
        return Version(base.major, base.minor, base.patch + 1)
