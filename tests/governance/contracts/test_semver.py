"""Tests for the SemverEngine: parse, compare, range matching, suggest_version."""

from __future__ import annotations

import pytest

from aeros.governance.contracts.model import (
    ECMContract,
    FunctionalSignature,
    VersionCompatibility,
)
from aeros.governance.contracts.semver import SemverEngine, Version


@pytest.fixture
def engine() -> SemverEngine:
    return SemverEngine()


class TestVersionParsing:
    def test_parse_simple(self, engine: SemverEngine) -> None:
        v = engine.parse("1.2.3")
        assert v == Version(1, 2, 3)

    def test_parse_zeros(self, engine: SemverEngine) -> None:
        v = engine.parse("0.0.0")
        assert v == Version(0, 0, 0)

    def test_parse_large_numbers(self, engine: SemverEngine) -> None:
        v = engine.parse("100.200.300")
        assert v == Version(100, 200, 300)

    def test_parse_invalid_format_raises(self, engine: SemverEngine) -> None:
        with pytest.raises(ValueError):
            engine.parse("1.2")

    def test_parse_non_numeric_raises(self, engine: SemverEngine) -> None:
        with pytest.raises(ValueError):
            engine.parse("1.x.3")

    def test_str_representation(self, engine: SemverEngine) -> None:
        v = engine.parse("3.14.15")
        assert str(v) == "3.14.15"


class TestVersionComparison:
    def test_equal(self, engine: SemverEngine) -> None:
        assert engine.compare(Version(1, 2, 3), Version(1, 2, 3)) == 0

    def test_less_than_major(self, engine: SemverEngine) -> None:
        assert engine.compare(Version(1, 9, 9), Version(2, 0, 0)) == -1

    def test_greater_than_minor(self, engine: SemverEngine) -> None:
        assert engine.compare(Version(1, 3, 0), Version(1, 2, 9)) == 1

    def test_patch_difference(self, engine: SemverEngine) -> None:
        assert engine.compare(Version(0, 1, 0), Version(0, 1, 1)) == -1

    def test_ordering_works_with_sort(self, engine: SemverEngine) -> None:
        versions = [Version(2, 0, 0), Version(1, 9, 9), Version(1, 0, 0)]
        assert sorted(versions) == [Version(1, 0, 0), Version(1, 9, 9), Version(2, 0, 0)]


class TestRangeMatching:
    def test_gte_match(self, engine: SemverEngine) -> None:
        assert engine.matches_range(Version(1, 2, 0), ">=1.2.0") is True

    def test_gte_no_match(self, engine: SemverEngine) -> None:
        assert engine.matches_range(Version(1, 1, 9), ">=1.2.0") is False

    def test_lt_match(self, engine: SemverEngine) -> None:
        assert engine.matches_range(Version(1, 9, 9), "<2.0.0") is True

    def test_lt_no_match(self, engine: SemverEngine) -> None:
        assert engine.matches_range(Version(2, 0, 0), "<2.0.0") is False

    def test_gt_match(self, engine: SemverEngine) -> None:
        assert engine.matches_range(Version(1, 0, 1), ">1.0.0") is True

    def test_lte_match(self, engine: SemverEngine) -> None:
        assert engine.matches_range(Version(1, 0, 0), "<=1.0.0") is True

    def test_exact_match(self, engine: SemverEngine) -> None:
        assert engine.matches_range(Version(1, 2, 3), "==1.2.3") is True

    def test_exact_no_match(self, engine: SemverEngine) -> None:
        assert engine.matches_range(Version(1, 2, 4), "==1.2.3") is False

    def test_multi_condition_match(self, engine: SemverEngine) -> None:
        assert engine.matches_range(Version(1, 5, 0), ">=1.0.0, <2.0.0") is True

    def test_multi_condition_fail_upper(self, engine: SemverEngine) -> None:
        assert engine.matches_range(Version(2, 0, 0), ">=1.0.0, <2.0.0") is False

    def test_multi_condition_fail_lower(self, engine: SemverEngine) -> None:
        assert engine.matches_range(Version(0, 9, 9), ">=1.0.0, <2.0.0") is False

    def test_ne_match(self, engine: SemverEngine) -> None:
        assert engine.matches_range(Version(1, 2, 4), "!=1.2.3") is True

    # Compatible release (~=) regression tests

    def test_compatible_release_exact_version_matches(self, engine: SemverEngine) -> None:
        """~=1.2.0 should match exactly 1.2.0."""
        assert engine.matches_range(Version(1, 2, 0), "~=1.2.0") is True

    def test_compatible_release_higher_patch_matches(self, engine: SemverEngine) -> None:
        """~=1.2.0 should match 1.2.5 (same major.minor, higher patch)."""
        assert engine.matches_range(Version(1, 2, 5), "~=1.2.0") is True

    def test_compatible_release_next_minor_does_not_match(self, engine: SemverEngine) -> None:
        """~=1.2.0 must NOT match 1.3.0 (next minor is the exclusive upper bound)."""
        assert engine.matches_range(Version(1, 3, 0), "~=1.2.0") is False

    def test_compatible_release_lower_patch_does_not_match(self, engine: SemverEngine) -> None:
        """~=1.2.3 must NOT match 1.2.2 (below target version)."""
        assert engine.matches_range(Version(1, 2, 2), "~=1.2.3") is False

    def test_compatible_release_different_major_does_not_match(self, engine: SemverEngine) -> None:
        """~=1.2.0 must NOT match 2.0.0."""
        assert engine.matches_range(Version(2, 0, 0), "~=1.2.0") is False

    def test_compatible_release_not_same_as_exact_equality(self, engine: SemverEngine) -> None:
        """Regression: ~= must not behave as ==. 1.2.5 satisfies ~=1.2.0 but != 1.2.0."""
        assert engine.matches_range(Version(1, 2, 5), "==1.2.0") is False
        assert engine.matches_range(Version(1, 2, 5), "~=1.2.0") is True


class TestSuggestVersion:
    def _make_contract(
        self,
        name: str = "test",
        version: str = "1.0.0",
        skills: tuple[str, ...] = (),
        breaking_changes: tuple[str, ...] = (),
    ) -> ECMContract:
        return ECMContract(
            name=name,
            version=version,
            functional=FunctionalSignature(skills=skills),
            compatibility=VersionCompatibility(breaking_changes=breaking_changes),
        )

    def test_patch_bump_no_changes(self, engine: SemverEngine) -> None:
        old = self._make_contract(version="1.0.0", skills=("a",))
        new = self._make_contract(version="1.0.0", skills=("a",))
        suggested = engine.suggest_version(old, new)
        assert suggested == Version(1, 0, 1)

    def test_minor_bump_new_skill(self, engine: SemverEngine) -> None:
        old = self._make_contract(version="1.0.0", skills=("a",))
        new = self._make_contract(version="1.0.0", skills=("a", "b"))
        suggested = engine.suggest_version(old, new)
        assert suggested == Version(1, 1, 0)

    def test_major_bump_removed_skill(self, engine: SemverEngine) -> None:
        old = self._make_contract(version="1.2.3", skills=("a", "b"))
        new = self._make_contract(version="1.2.3", skills=("a",))
        suggested = engine.suggest_version(old, new)
        assert suggested == Version(2, 0, 0)

    def test_major_bump_breaking_change_added(self, engine: SemverEngine) -> None:
        old = self._make_contract(version="1.0.0", skills=("a",))
        new = self._make_contract(
            version="1.0.0", skills=("a",), breaking_changes=("dropped field X",)
        )
        suggested = engine.suggest_version(old, new)
        assert suggested == Version(2, 0, 0)

    def test_major_resets_minor_and_patch(self, engine: SemverEngine) -> None:
        old = self._make_contract(version="3.5.2", skills=("a", "b"))
        new = self._make_contract(version="3.5.2", skills=("a",))
        suggested = engine.suggest_version(old, new)
        assert suggested == Version(4, 0, 0)
