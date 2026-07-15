"""ECM version compatibility tests — cross-version, multi-ECM, edge cases.

These tests extend the Ver dimension coverage beyond the basic in-range / out-of-range
checks in test_contract_check_ver.py. They cover:

1. Cross-version upgrade/rollback paths (simulating evolution pipeline scenarios)
2. Multi-ECM mixed version environments (fleet with different contract versions)
3. Semver edge cases (prerelease, post-release, compound ranges, caret/tilde)
4. ContractChecker.check() returning correct version metadata
5. Version mismatch between planner claim and ECM across multiple capabilities
6. Boundary: exact version boundary, one-patch-off, just-outside-range
7. Evolution-style multi-version registry simulation
"""

from __future__ import annotations

import pytest
from packaging.version import Version

from aeros.providers.contract import ContractAssertion, VerAssertion
from aeros.providers.types import ProposedSkill
from bridge.app.aeros.contract import ContractChecker


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def checker() -> ContractChecker:
    """Default ContractChecker using shipped contract JSONs."""
    return ContractChecker()


@pytest.fixture()
def multi_version_checker() -> ContractChecker:
    """ContractChecker with multiple capabilities at different versions.

    Simulates a realistic fleet state where different capabilities have
    evolved independently:
      - capability.alpha   v1.0.0  (stable baseline)
      - capability.beta    v2.3.1  (recently upgraded)
      - capability.gamma   v0.9.0  (pre-release/legacy)
      - capability.delta   v1.0.0  (same version as alpha, different cap)
    """
    return ContractChecker(
        contracts={
            "capability.alpha": {
                "capability": "capability.alpha",
                "ecm_name": "AlphaECM",
                "contract_version": "1.0.0",
            },
            "capability.beta": {
                "capability": "capability.beta",
                "ecm_name": "BetaECM",
                "contract_version": "2.3.1",
            },
            "capability.gamma": {
                "capability": "capability.gamma",
                "ecm_name": "GammaECM",
                "contract_version": "0.9.0",
            },
            "capability.delta": {
                "capability": "capability.delta",
                "ecm_name": "DeltaECM",
                "contract_version": "1.0.0",
            },
        }
    )


def _skill(
    skill_id: str,
    ecm_id: str = "TestECM",
    ver: VerAssertion | None = None,
) -> ProposedSkill:
    """Build a ProposedSkill with optional Ver contract assertion."""
    contract = ContractAssertion(ver=ver) if ver is not None else None
    return ProposedSkill(
        skill_id=skill_id,
        ecm_id=ecm_id,
        contract=contract,
    )


# ---------------------------------------------------------------------------
# 1. Cross-version upgrade/rollback path simulation
# ---------------------------------------------------------------------------

class TestCrossVersionUpgradeRollback:
    """Simulate the evolution pipeline's upgrade then rollback scenario.

    Ver dimension must correctly accept/reject as the active ECM version
    moves between upgrades and rollbacks. The planner's ecm_version_range
    stays fixed; the ECM version changes.
    """

    def test_planner_range_accepts_both_v1_and_v2(self, checker: ContractChecker) -> None:
        """A planner written for a wide range (>=1.0.0,<3.0.0) should accept
        both v1.x and v2.x ECM contracts."""
        # Shipped ECM is v1.0.0 — wide range passes.
        skill_v1 = _skill(
            "manipulation.grasp",
            ver=VerAssertion(ecm_version_range=">=1.0.0,<3.0.0"),
        )
        assert checker.check_skill(skill_v1) == []

        # Simulate v2 contract
        checker_v2 = ContractChecker(
            contracts={
                "manipulation.grasp": {
                    "capability": "manipulation.grasp",
                    "ecm_name": "ManipulationECM",
                    "contract_version": "2.0.0",
                }
            }
        )
        skill_v2 = _skill(
            "manipulation.grasp",
            ver=VerAssertion(ecm_version_range=">=1.0.0,<3.0.0"),
        )
        assert checker_v2.check_skill(skill_v2) == []

    def test_rollback_from_v2_to_v1_with_narrow_range_fails(self) -> None:
        """Planner written against v2 only (>=2.0.0,<3.0.0) must fail after
        rollback to v1."""
        checker_v2 = ContractChecker(
            contracts={
                "manipulation.grasp": {
                    "capability": "manipulation.grasp",
                    "ecm_name": "ManipulationECM",
                    "contract_version": "2.0.0",
                }
            }
        )
        skill = _skill(
            "manipulation.grasp",
            ver=VerAssertion(ecm_version_range=">=2.0.0,<3.0.0"),
        )
        # On v2: passes
        assert checker_v2.check_skill(skill) == []

        # After rollback to v1: fails
        checker_v1 = ContractChecker(
            contracts={
                "manipulation.grasp": {
                    "capability": "manipulation.grasp",
                    "ecm_name": "ManipulationECM",
                    "contract_version": "1.0.0",
                }
            }
        )
        failures = checker_v1.check_skill(skill)
        assert len(failures) == 1
        assert "ver.ecm_version_range" in failures[0]
        assert "1.0.0" in failures[0]

    def test_upgrade_breaking_planner_with_breaking_change_flag(self) -> None:
        """Planner upgrades ECM from v1 to v2, declares a breaking_changes list.
        check_skill should still pass (breaking_changes is a review signal,
        not a hard failure), and review_signals should surface the flag."""
        checker_v2 = ContractChecker(
            contracts={
                "manipulation.grasp": {
                    "capability": "manipulation.grasp",
                    "ecm_name": "ManipulationECM",
                    "contract_version": "2.0.0",
                }
            }
        )
        skill = _skill(
            "manipulation.grasp",
            ver=VerAssertion(
                ecm_version_range=">=2.0.0,<3.0.0",
                breaking_changes=["grasp signature changed: force_n -> max_force_n"],
            ),
        )
        assert checker_v2.check_skill(skill) == []
        signals = checker_v2.review_signals(skill)
        assert any("ver.breaking_changes" in s for s in signals)
        assert any("force_n" in s for s in signals)

    def test_major_version_skip_fails(self) -> None:
        """Skipping a major version (v1 → v3) must fail when planner range
        only covers the current major."""
        # Planner written for v1.x
        checker_v3 = ContractChecker(
            contracts={
                "test.cap": {
                    "capability": "test.cap",
                    "ecm_name": "TestECM",
                    "contract_version": "3.0.0",
                }
            }
        )
        skill = _skill(
            "test.cap",
            ver=VerAssertion(ecm_version_range=">=1.0.0,<2.0.0"),
        )
        failures = checker_v3.check_skill(skill)
        assert len(failures) == 1
        assert "3.0.0" in failures[0]


# ---------------------------------------------------------------------------
# 2. Multi-ECM mixed version environments
# ---------------------------------------------------------------------------

class TestMultiECMMixedVersions:
    """Test scenarios where multiple capabilities coexist at different versions
    in the same registry — the realistic fleet state after partial upgrades."""

    def test_all_four_capabilities_checked_independently(
        self, multi_version_checker: ContractChecker,
    ) -> None:
        """Each capability's Ver check is independent — no cross-capability
        version contamination."""
        skills = [
            _skill("capability.alpha", ver=VerAssertion(ecm_version_range=">=1.0.0")),
            _skill("capability.beta", ver=VerAssertion(ecm_version_range=">=2.0.0")),
            _skill("capability.gamma", ver=VerAssertion(ecm_version_range=">=0.5.0")),
            _skill("capability.delta", ver=VerAssertion(ecm_version_range=">=1.0.0")),
        ]
        for skill in skills:
            assert multi_version_checker.check_skill(skill) == [], (
                f"{skill.skill_id} should pass Ver check"
            )

    def test_mixed_version_partial_failure(
        self, multi_version_checker: ContractChecker,
    ) -> None:
        """In a mixed-version fleet, some capabilities pass and some fail Ver
        independently."""
        # alpha at v1.0.0 — planner asks for >=2.0 → fail
        fail_skill = _skill(
            "capability.alpha",
            ver=VerAssertion(ecm_version_range=">=2.0.0"),
        )
        failures = multi_version_checker.check_skill(fail_skill)
        assert len(failures) == 1
        assert "1.0.0" in failures[0]

        # beta at v2.3.1 — planner asks for >=2.0 → pass
        ok_skill = _skill(
            "capability.beta",
            ver=VerAssertion(ecm_version_range=">=2.0.0"),
        )
        assert multi_version_checker.check_skill(ok_skill) == []

    def test_same_version_different_capabilities(
        self, multi_version_checker: ContractChecker,
    ) -> None:
        """alpha and delta are both at v1.0.0 but are different capabilities.
        The checker must not confuse their contract entries."""
        alpha_view = multi_version_checker.view("capability.alpha")
        delta_view = multi_version_checker.view("capability.delta")
        assert alpha_view is not None
        assert delta_view is not None
        assert alpha_view.contract_version == "1.0.0"
        assert delta_view.contract_version == "1.0.0"
        assert alpha_view.ecm_name == "AlphaECM"
        assert delta_view.ecm_name == "DeltaECM"

    @pytest.mark.asyncio
    async def test_check_method_returns_correct_versions(
        self, multi_version_checker: ContractChecker,
    ) -> None:
        """ContractChecker.check() must return the actual contract_version
        for each capability in a mixed-version environment."""
        results = await multi_version_checker.check([
            "capability.alpha",
            "capability.beta",
            "capability.gamma",
            "capability.delta",
        ])
        versions = {r.capability: r.version for r in results}
        assert versions == {
            "capability.alpha": "1.0.0",
            "capability.beta": "2.3.1",
            "capability.gamma": "0.9.0",
            "capability.delta": "1.0.0",
        }


# ---------------------------------------------------------------------------
# 3. Semver edge cases
# ---------------------------------------------------------------------------

class TestSemverEdgeCases:
    """Pin behaviour for semver constructs that real planner ranges will use."""

    def test_caret_range_resolved_as_compatible(self, checker: ContractChecker) -> None:
        """Shipped grasp is v1.0.0; caret-style >=1.0.0,<2.0.0 passes."""
        skill = _skill(
            "manipulation.grasp",
            ver=VerAssertion(ecm_version_range=">=1.0.0,<2.0.0"),
        )
        assert checker.check_skill(skill) == []

    def test_tilde_range_resolved_as_compatible(self, checker: ContractChecker) -> None:
        """Tilde semantics: >=1.0.0,<1.1.0 — v1.0.0 ECM passes."""
        skill = _skill(
            "manipulation.grasp",
            ver=VerAssertion(ecm_version_range=">=1.0.0,<1.1.0"),
        )
        assert checker.check_skill(skill) == []

    def test_compound_range_with_or_passes(self, checker: ContractChecker) -> None:
        """SpecifierSet supports comma-separated AND constraints.
        Both conditions must be satisfied."""
        skill = _skill(
            "manipulation.grasp",
            ver=VerAssertion(ecm_version_range=">=1.0.0,<2.0.0,!=1.5.0"),
        )
        assert checker.check_skill(skill) == []

    def test_exclusion_clause_excludes_current_version(self, checker: ContractChecker) -> None:
        """Range >=1.0.0,!=1.0.0 excludes the shipped v1.0.0 — must fail."""
        skill = _skill(
            "manipulation.grasp",
            ver=VerAssertion(ecm_version_range=">=1.0.0,!=1.0.0"),
        )
        failures = checker.check_skill(skill)
        assert len(failures) == 1
        assert "ver.ecm_version_range" in failures[0]

    def test_upper_bound_exclusive_at_exact_boundary(self) -> None:
        """ECM at v2.0.0, planner range <2.0.0 → fail (boundary is exclusive)."""
        c = ContractChecker(
            contracts={
                "boundary.cap": {
                    "capability": "boundary.cap",
                    "ecm_name": "BoundaryECM",
                    "contract_version": "2.0.0",
                }
            }
        )
        skill = _skill(
            "boundary.cap",
            ver=VerAssertion(ecm_version_range=">=1.0.0,<2.0.0"),
        )
        failures = c.check_skill(skill)
        assert len(failures) == 1

    def test_lower_bound_inclusive_at_exact_boundary(self) -> None:
        """ECM at v1.0.0, planner range >=1.0.0 → pass (boundary is inclusive)."""
        c = ContractChecker(
            contracts={
                "boundary.cap": {
                    "capability": "boundary.cap",
                    "ecm_name": "BoundaryECM",
                    "contract_version": "1.0.0",
                }
            }
        )
        skill = _skill(
            "boundary.cap",
            ver=VerAssertion(ecm_version_range=">=1.0.0,<2.0.0"),
        )
        assert c.check_skill(skill) == []

    def test_one_patch_off_upper_bound_fails(self) -> None:
        """ECM at v1.2.0, planner range <1.2.0 → fail."""
        c = ContractChecker(
            contracts={
                "patch.cap": {
                    "capability": "patch.cap",
                    "ecm_name": "PatchECM",
                    "contract_version": "1.2.0",
                }
            }
        )
        skill = _skill(
            "patch.cap",
            ver=VerAssertion(ecm_version_range="<1.2.0"),
        )
        failures = c.check_skill(skill)
        assert len(failures) == 1
        assert "1.2.0" in failures[0]

    def test_wildcard_star_passes_any_version(self, checker: ContractChecker) -> None:
        """An empty SpecifierSet (no constraints) matches everything —
        equivalent to '*'. VerAssertion() with no range already tested,
        but let's be explicit that no version claim = no version failure."""
        skill = _skill(
            "manipulation.grasp",
            ver=VerAssertion(),
        )
        assert checker.check_skill(skill) == []


# ---------------------------------------------------------------------------
# 4. ContractChecker.check() version metadata correctness
# ---------------------------------------------------------------------------

class TestCheckMethodVersionMetadata:
    """ContractChecker.check() returns ContractCheckResult with version field.
    Verify the version reported matches the actual ECM contract_version."""

    @pytest.mark.asyncio
    async def test_check_returns_shipped_version_for_grasp(
        self, checker: ContractChecker,
    ) -> None:
        """Grasp ECM ships at v1.0.0 — check() must report exactly that."""
        results = await checker.check(["manipulation.grasp"])
        assert results[0].version == "1.0.0"

    @pytest.mark.asyncio
    async def test_check_returns_shipped_version_for_locate(
        self, checker: ContractChecker,
    ) -> None:
        """Locate object ECM ships at v1.1.0 — check() must report exactly that."""
        results = await checker.check(["perception.locate_object"])
        assert results[0].version == "1.1.0"

    @pytest.mark.asyncio
    async def test_check_returns_shipped_version_for_navigation(
        self, checker: ContractChecker,
    ) -> None:
        """Navigation ECM ships at v1.2.0 — check() must report exactly that."""
        results = await checker.check(["navigation.move_to"])
        assert results[0].version == "1.2.0"

    @pytest.mark.asyncio
    async def test_check_mixed_shipped_capabilities(
        self, checker: ContractChecker,
    ) -> None:
        """All shipped capabilities checked at once — versions must match
        their respective contract JSON files."""
        results = await checker.check([
            "manipulation.grasp",
            "perception.locate_object",
            "navigation.move_to",
        ])
        versions = {r.capability: r.version for r in results}
        assert versions["manipulation.grasp"] == "1.0.0"
        assert versions["perception.locate_object"] == "1.1.0"
        assert versions["navigation.move_to"] == "1.2.0"


# ---------------------------------------------------------------------------
# 5. Runtime version range (runtime_version_range field)
# ---------------------------------------------------------------------------

class TestRuntimeVersionRange:
    """VerAssertion also has runtime_version_range. Currently ContractChecker
    does not hard-check this field (no runtime version in the contract JSON),
    but we pin the behaviour: a runtime_version_range claim alone must not
    cause failures."""

    def test_runtime_version_range_alone_no_hard_failure(
        self, checker: ContractChecker,
    ) -> None:
        """A planner declaring only runtime_version_range should not get a
        Ver hard failure — the field is not checked against the ECM contract
        because ECM JSONs don't declare a runtime_version."""
        skill = _skill(
            "manipulation.grasp",
            ver=VerAssertion(runtime_version_range=">=0.15.0"),
        )
        assert checker.check_skill(skill) == []

    def test_runtime_and_ecm_ranges_together(self, checker: ContractChecker) -> None:
        """Both ranges present — only ecm_version_range is hard-checked."""
        skill = _skill(
            "manipulation.grasp",
            ver=VerAssertion(
                ecm_version_range=">=1.0.0,<2.0.0",
                runtime_version_range=">=0.15.0",
            ),
        )
        assert checker.check_skill(skill) == []


# ---------------------------------------------------------------------------
# 6. Review signals across version transitions
# ---------------------------------------------------------------------------

class TestVersionTransitionReviewSignals:
    """When ECMs are upgraded, the planner may declare review signals.
    Verify these surface correctly across simulated version transitions."""

    def test_upgrade_with_all_three_signals(self) -> None:
        """A major upgrade that touches API, resources, and policies should
        surface all three review signals."""
        c = ContractChecker(
            contracts={
                "test.cap": {
                    "capability": "test.cap",
                    "ecm_name": "TestECM",
                    "contract_version": "2.0.0",
                }
            }
        )
        skill = _skill(
            "test.cap",
            ver=VerAssertion(
                ecm_version_range=">=2.0.0,<3.0.0",
                breaking_changes=["API completely rewritten"],
                resource_change=True,
                policy_change=True,
            ),
        )
        assert c.check_skill(skill) == []  # no hard failure
        signals = c.review_signals(skill)
        assert len(signals) == 3

    def test_patch_upgrade_no_signals(self) -> None:
        """A patch-level upgrade with no breaking changes should produce
        zero review signals."""
        c = ContractChecker(
            contracts={
                "test.cap": {
                    "capability": "test.cap",
                    "ecm_name": "TestECM",
                    "contract_version": "1.0.1",
                }
            }
        )
        skill = _skill(
            "test.cap",
            ver=VerAssertion(ecm_version_range=">=1.0.0,<2.0.0"),
        )
        assert c.check_skill(skill) == []
        assert c.review_signals(skill) == []

    def test_signals_independent_of_version_compatibility(self) -> None:
        """Review signals should surface even when the version range fails,
        so the human reviewer sees the full picture of what the planner
        intended."""
        c = ContractChecker(
            contracts={
                "test.cap": {
                    "capability": "test.cap",
                    "ecm_name": "TestECM",
                    "contract_version": "1.0.0",
                }
            }
        )
        skill = _skill(
            "test.cap",
            ver=VerAssertion(
                ecm_version_range=">=2.0.0,<3.0.0",
                breaking_changes=["v2 migration"],
            ),
        )
        # Hard failure on version range
        failures = c.check_skill(skill)
        assert any("ver.ecm_version_range" in f for f in failures)
        # But signals still surface
        signals = c.review_signals(skill)
        assert any("ver.breaking_changes" in s for s in signals)


# ---------------------------------------------------------------------------
# 7. Prerelease / post-release semver
# ---------------------------------------------------------------------------

class TestPrereleaseSemver:
    """packaging.Version handles PEP 440 prerelease semantics. Pin the
    behaviour for alpha/beta/rc tags that real ECMs may use."""

    def test_prerelease_version_below_release(self) -> None:
        """A prerelease v1.0.0rc1 is *below* v1.0.0 per PEP 440.
        A range >=1.0.0 excludes the release candidate."""
        c = ContractChecker(
            contracts={
                "pre.cap": {
                    "capability": "pre.cap",
                    "ecm_name": "PreECM",
                    "contract_version": "1.0.0rc1",
                }
            }
        )
        skill = _skill(
            "pre.cap",
            ver=VerAssertion(ecm_version_range=">=1.0.0"),
        )
        failures = c.check_skill(skill)
        assert len(failures) == 1
        assert "1.0.0rc1" in failures[0]

    def test_prerelease_accepted_by_explicit_range(self) -> None:
        """Range that explicitly includes prereleases should pass."""
        c = ContractChecker(
            contracts={
                "pre.cap": {
                    "capability": "pre.cap",
                    "ecm_name": "PreECM",
                    "contract_version": "1.0.0rc1",
                }
            }
        )
        # >=0.9.0 includes 1.0.0rc1 because PEP 440 ordering puts rc1 < 1.0.0
        # but >=0.9.0 still includes it
        skill = _skill(
            "pre.cap",
            ver=VerAssertion(ecm_version_range=">=0.9.0"),
        )
        # Actually: in PEP 440, 1.0.0rc1 >= 0.9.0 is True
        assert c.check_skill(skill) == []

    def test_alpha_version_explicitly_matched(self) -> None:
        """Range ==1.0.0a1 matches ECM at exactly 1.0.0a1."""
        c = ContractChecker(
            contracts={
                "alpha.cap": {
                    "capability": "alpha.cap",
                    "ecm_name": "AlphaECM",
                    "contract_version": "1.0.0a1",
                }
            }
        )
        skill_exact = _skill(
            "alpha.cap",
            ver=VerAssertion(ecm_version_range="==1.0.0a1"),
        )
        assert c.check_skill(skill_exact) == []

        skill_wrong = _skill(
            "alpha.cap",
            ver=VerAssertion(ecm_version_range="==1.0.0"),
        )
        failures = c.check_skill(skill_wrong)
        assert len(failures) == 1


# ---------------------------------------------------------------------------
# 8. Error resilience for version edge cases
# ---------------------------------------------------------------------------

class TestVersionErrorResilience:
    """Malformed version strings and ranges must degrade gracefully."""

    def test_ecm_with_non_semver_version(self) -> None:
        """ECM contract_version 'not_a_version' should produce a clear
        failure, not a crash."""
        c = ContractChecker(
            contracts={
                "bad.cap": {
                    "capability": "bad.cap",
                    "ecm_name": "BadECM",
                    "contract_version": "not_a_version",
                }
            }
        )
        skill = _skill(
            "bad.cap",
            ver=VerAssertion(ecm_version_range=">=1.0.0"),
        )
        failures = c.check_skill(skill)
        assert len(failures) == 1
        assert "not a valid semver" in failures[0]

    def test_empty_ecm_version_string(self) -> None:
        """Empty contract_version defaults to '0.0.0' in _build_view.
        Range >=1.0.0 should fail against 0.0.0."""
        c = ContractChecker(
            contracts={
                "empty.cap": {
                    "capability": "empty.cap",
                    "ecm_name": "EmptyECM",
                    # No contract_version field → defaults to "0.0.0"
                }
            }
        )
        skill = _skill(
            "empty.cap",
            ver=VerAssertion(ecm_version_range=">=1.0.0"),
        )
        failures = c.check_skill(skill)
        assert len(failures) == 1

    def test_empty_version_range_string_no_crash(self, checker: ContractChecker) -> None:
        """Empty string as version range — SpecifierSet('') matches everything."""
        skill = _skill(
            "manipulation.grasp",
            ver=VerAssertion(ecm_version_range=""),
        )
        # Empty SpecifierSet matches everything — no failure
        assert checker.check_skill(skill) == []

    def test_whitespace_in_version_range(self, checker: ContractChecker) -> None:
        """Whitespace around the range is tolerated by SpecifierSet."""
        skill = _skill(
            "manipulation.grasp",
            ver=VerAssertion(ecm_version_range="  >= 1.0.0 , < 2.0.0  "),
        )
        assert checker.check_skill(skill) == []


# ---------------------------------------------------------------------------
# 9. Shipped contract version snapshot
# ---------------------------------------------------------------------------

class TestShippedContractVersionSnapshot:
    """Pin the exact contract_version of every shipped ECM contract.
    If someone bumps a version without updating tests, this catches it."""

    @pytest.mark.parametrize(
        ("capability", "expected_version"),
        [
            ("manipulation.grasp", "1.0.0"),
            ("manipulation.place", "1.2.0"),
            ("perception.locate_object", "1.1.0"),
            ("navigation.move_to", "1.2.0"),
            ("manipulation.fold_and_pinch", "1.1.0"),
        ],
    )
    def test_shipped_contract_version(
        self,
        checker: ContractChecker,
        capability: str,
        expected_version: str,
    ) -> None:
        """Each shipped contract must report its pinned version."""
        view = checker.view(capability)
        assert view is not None, f"Missing contract for {capability}"
        assert view.contract_version == expected_version, (
            f"{capability}: expected {expected_version}, got {view.contract_version}"
        )
