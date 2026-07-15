"""Tests for the CertificationPipeline."""

from __future__ import annotations

import pytest

from aeros.marketplace.certification import CertificationPipeline
from aeros.marketplace.enums import CertificationTier, ECMLicense, JobStatus, PricingType
from aeros.marketplace.models import (
    ECMPackage,
    HardwareReqs,
    PricingModel,
    SkillSpec,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_package(
    package_id: str = "pkg-a",
    name: str = "Package A",
    version: str = "1.0.0",
    skills: tuple[SkillSpec, ...] | None = None,
    contract: dict | None = None,
    author: str = "alice",
) -> ECMPackage:
    if skills is None:
        skills = (SkillSpec(id="pick", entry="pkg.skills:pick"),)
    return ECMPackage(
        package_id=package_id,
        name=name,
        version=version,
        author=author,
        license=ECMLicense.MIT,
        tier=CertificationTier.BASIC,
        pricing=PricingModel(type=PricingType.FREE),
        hardware=HardwareReqs(),
        contract=contract or {"type": "object", "properties": {}},
        skills=skills,
        published_at="2026-01-01T00:00:00+00:00",
    )


@pytest.fixture
def pipeline() -> CertificationPipeline:
    return CertificationPipeline()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestSubmit:
    def test_submit_returns_pending_job(self, pipeline: CertificationPipeline) -> None:
        """submit() returns a CertificationJob in PENDING status."""
        pkg = _make_package()
        job = pipeline.submit(pkg, CertificationTier.BASIC)
        assert job.status == JobStatus.PENDING
        assert job.package_id == "pkg-a"
        assert job.version == "1.0.0"

    def test_submit_stores_job_for_retrieval(self, pipeline: CertificationPipeline) -> None:
        """Submitted job can be retrieved by get_job()."""
        pkg = _make_package()
        job = pipeline.submit(pkg, CertificationTier.BASIC)
        retrieved = pipeline.get_job(job.job_id)
        assert retrieved is not None
        assert retrieved.job_id == job.job_id

    def test_get_job_unknown_returns_none(self, pipeline: CertificationPipeline) -> None:
        """get_job() returns None for unknown job_id."""
        assert pipeline.get_job("nonexistent") is None


class TestBasicCertification:
    def test_basic_certification_valid_package_passes(
        self, pipeline: CertificationPipeline
    ) -> None:
        """Valid package passes BASIC certification."""
        pkg = _make_package()
        job = pipeline.submit(pkg, CertificationTier.BASIC)
        completed = pipeline.run(job.job_id)
        assert completed.status == JobStatus.PASSED
        assert len(completed.steps) == 2

    def test_basic_certification_produces_record(self, pipeline: CertificationPipeline) -> None:
        """Completed BASIC certification produces a CertificationRecord."""
        pkg = _make_package()
        job = pipeline.submit(pkg, CertificationTier.BASIC)
        pipeline.run(job.job_id)
        record = pipeline.get_record("pkg-a", "1.0.0")
        assert record is not None
        assert record.passed is True

    def test_missing_name_fails_schema_validation(self, pipeline: CertificationPipeline) -> None:
        """Package with empty name fails schema validation step."""
        # Manually create invalid package
        invalid_pkg = ECMPackage(
            package_id="pkg-bad",
            name="",  # empty name
            version="1.0.0",
            author="alice",
            license=ECMLicense.MIT,
            tier=CertificationTier.BASIC,
            pricing=PricingModel(type=PricingType.FREE),
            hardware=HardwareReqs(),
            contract={"type": "object"},
            skills=(),
            published_at="2026-01-01T00:00:00+00:00",
        )
        job = pipeline.submit(invalid_pkg, CertificationTier.BASIC)
        completed = pipeline.run(job.job_id)
        assert completed.status == JobStatus.FAILED
        assert completed.failure_reason is not None

    def test_missing_contract_fails_schema_validation(
        self, pipeline: CertificationPipeline
    ) -> None:
        """Package with empty contract fails schema validation."""
        invalid_pkg = ECMPackage(
            package_id="pkg-bad",
            name="Bad Pkg",
            version="1.0.0",
            author="alice",
            license=ECMLicense.MIT,
            tier=CertificationTier.BASIC,
            pricing=PricingModel(type=PricingType.FREE),
            hardware=HardwareReqs(),
            contract={},  # empty contract
            skills=(),
            published_at="2026-01-01T00:00:00+00:00",
        )
        job = pipeline.submit(invalid_pkg, CertificationTier.BASIC)
        completed = pipeline.run(job.job_id)
        assert completed.status == JobStatus.FAILED


class TestStandardCertification:
    def test_standard_runs_additional_steps(self, pipeline: CertificationPipeline) -> None:
        """STANDARD certification runs 4 steps: schema, static, sandbox, contract."""
        pkg = _make_package()
        job = pipeline.submit(pkg, CertificationTier.STANDARD)
        completed = pipeline.run(job.job_id)
        assert completed.status == JobStatus.PASSED
        step_names = [s.name for s in completed.steps]
        assert "schema_validation" in step_names
        assert "static_analysis" in step_names
        assert "sandbox_smoke" in step_names
        assert "contract_compliance" in step_names

    def test_invalid_skill_entry_fails_static_analysis(
        self, pipeline: CertificationPipeline
    ) -> None:
        """Skill with missing ':' separator fails static analysis."""
        pkg = _make_package(skills=(SkillSpec(id="bad-skill", entry="no_separator"),))
        job = pipeline.submit(pkg, CertificationTier.STANDARD)
        completed = pipeline.run(job.job_id)
        assert completed.status == JobStatus.FAILED
        failed_steps = [s for s in completed.steps if s.status == JobStatus.FAILED]
        assert any("static_analysis" in s.name for s in failed_steps)


class TestPremiumCertification:
    def test_premium_awaits_human_review(self, pipeline: CertificationPipeline) -> None:
        """PREMIUM certification reaches AWAITING_REVIEW status."""
        pkg = _make_package()
        job = pipeline.submit(pkg, CertificationTier.PREMIUM)
        completed = pipeline.run(job.job_id)
        assert completed.status == JobStatus.AWAITING_REVIEW

    def test_premium_includes_endurance_step(self, pipeline: CertificationPipeline) -> None:
        """PREMIUM pipeline includes endurance test step."""
        pkg = _make_package()
        job = pipeline.submit(pkg, CertificationTier.PREMIUM)
        completed = pipeline.run(job.job_id)
        step_names = [s.name for s in completed.steps]
        assert "endurance" in step_names


class TestJobStatus:
    def test_run_unknown_job_raises(self, pipeline: CertificationPipeline) -> None:
        """run() raises KeyError for unknown job_id."""
        with pytest.raises(KeyError):
            pipeline.run("nonexistent-job")

    def test_completed_at_set_after_run(self, pipeline: CertificationPipeline) -> None:
        """completed_at is set after pipeline execution."""
        pkg = _make_package()
        job = pipeline.submit(pkg, CertificationTier.BASIC)
        completed = pipeline.run(job.job_id)
        assert completed.completed_at is not None
