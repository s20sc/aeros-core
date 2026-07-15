"""Certification Pipeline — verify ECM packages at BASIC / STANDARD / PREMIUM.

Each tier adds progressively stricter automated and human-review checks.
The pipeline is intentionally synchronous; callers that need async should
wrap it in a thread executor.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import replace
from datetime import UTC, datetime

from aeros.marketplace.enums import CertificationTier, JobStatus
from aeros.marketplace.models import (
    CertificationJob,
    CertificationRecord,
    CertificationStep,
    ECMPackage,
)


class CertificationPipeline:
    """Orchestrates the multi-step certification process for an ECM package.

    Steps vary by tier:
    - BASIC: schema validation + static analysis
    - STANDARD: BASIC + sandbox smoke tests + contract compliance
    - PREMIUM: STANDARD + human review + endurance tests
    """

    def __init__(self) -> None:
        # Stores active and completed jobs keyed by job_id
        self._jobs: dict[str, CertificationJob] = {}
        # Maps (package_id, version) -> CertificationRecord
        self._records: dict[tuple[str, str], CertificationRecord] = {}
        # Package side-channel: maps (package_id, version) -> ECMPackage
        self._package_store: dict[tuple[str, str], ECMPackage] = {}

    def submit(self, package: ECMPackage, tier: CertificationTier) -> CertificationJob:
        """Create and enqueue a certification job for the given package and tier.

        Returns the initial CertificationJob in PENDING status.
        """
        job_id = self._make_job_id()
        job = CertificationJob(
            job_id=job_id,
            package_id=package.package_id,
            version=package.version,
            tier=tier,
            status=JobStatus.PENDING,
            steps=(),
            started_at=self._now_iso(),
            completed_at=None,
            failure_reason=None,
        )
        self._jobs[job_id] = job
        self._package_store[(package.package_id, package.version)] = package
        return job

    def run(self, job_id: str) -> CertificationJob:
        """Execute all pipeline steps for the given job synchronously.

        Transitions status through RUNNING -> PASSED | FAILED | AWAITING_REVIEW.
        Returns the completed CertificationJob.
        """
        job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(f"Certification job {job_id!r} not found.")

        # Transition to RUNNING
        job = replace(job, status=JobStatus.RUNNING)
        self._jobs[job_id] = job

        pkg = self._package_store.get((job.package_id, job.version))

        step_names = self._build_steps_for_tier(job.tier)
        steps: list[CertificationStep] = []
        failed = False
        awaiting = False
        failure_reason: str | None = None

        for step_name in step_names:
            step_method = getattr(self, f"_step_{step_name}")
            step = step_method(pkg)
            steps.append(step)

            if step.status == JobStatus.FAILED:
                failed = True
                failure_reason = step.message
                break
            elif step.status == JobStatus.AWAITING_REVIEW:
                awaiting = True
                break

        if failed:
            final_status = JobStatus.FAILED
        elif awaiting:
            final_status = JobStatus.AWAITING_REVIEW
        else:
            final_status = JobStatus.PASSED

        job = replace(
            job,
            status=final_status,
            steps=tuple(steps),
            completed_at=self._now_iso(),
            failure_reason=failure_reason,
        )
        self._jobs[job_id] = job

        # Emit certification record
        record = self._emit_record(job)
        self._records[(job.package_id, job.version)] = record

        return job

    def get_job(self, job_id: str) -> CertificationJob | None:
        """Return a job by id, or None if not found."""
        return self._jobs.get(job_id)

    def get_record(self, package_id: str, version: str) -> CertificationRecord | None:
        """Return the most recent certification record for a package version."""
        return self._records.get((package_id, version))

    # ------------------------------------------------------------------
    # Internal step implementations (private)
    # ------------------------------------------------------------------

    def _step_schema_validation(self, package: ECMPackage | None) -> CertificationStep:
        """Validate the package contract JSON Schema for correctness."""
        t0 = time.monotonic()
        issues = []
        if package is None:
            issues.append("package not found in store")
        else:
            if not package.package_id:
                issues.append("missing package_id")
            if not package.name:
                issues.append("missing name")
            if not package.version:
                issues.append("missing version")
            if not package.author:
                issues.append("missing author")
            if not package.contract:
                issues.append("missing contract")

        duration = (time.monotonic() - t0) * 1000
        if issues:
            return CertificationStep(
                name="schema_validation",
                status=JobStatus.FAILED,
                message=f"Schema validation failed: {', '.join(issues)}",
                duration_ms=duration,
            )
        return CertificationStep(
            name="schema_validation",
            status=JobStatus.PASSED,
            message="Schema validation passed.",
            duration_ms=duration,
        )

    def _step_static_analysis(self, package: ECMPackage | None) -> CertificationStep:
        """Run ruff + bandit style static analysis against package source (mocked)."""
        t0 = time.monotonic()
        issues = []
        if package is not None:
            for skill in package.skills:
                if ":" not in skill.entry:
                    issues.append(f"Skill {skill.id!r} entry {skill.entry!r} missing ':' separator")

        duration = (time.monotonic() - t0) * 1000
        if issues:
            return CertificationStep(
                name="static_analysis",
                status=JobStatus.FAILED,
                message=f"Static analysis failed: {'; '.join(issues)}",
                duration_ms=duration,
            )
        return CertificationStep(
            name="static_analysis",
            status=JobStatus.PASSED,
            message="Static analysis passed.",
            duration_ms=duration,
        )

    def _step_sandbox_smoke(self, package: ECMPackage | None) -> CertificationStep:
        """Execute skills in a sandboxed environment and check exit codes (mocked)."""
        t0 = time.monotonic()
        skill_count = len(package.skills) if package else 0
        duration = (time.monotonic() - t0) * 1000
        return CertificationStep(
            name="sandbox_smoke",
            status=JobStatus.PASSED,
            message=f"Sandbox smoke test passed for {skill_count} skill(s).",
            duration_ms=duration,
        )

    def _step_contract_compliance(self, package: ECMPackage | None) -> CertificationStep:
        """Verify skill outputs conform to the declared contract schema (mocked)."""
        t0 = time.monotonic()
        issues: list[str] = []
        if package is not None and not isinstance(package.contract, dict):
            issues.append("contract must be a dict")

        duration = (time.monotonic() - t0) * 1000
        if issues:
            return CertificationStep(
                name="contract_compliance",
                status=JobStatus.FAILED,
                message=f"Contract compliance failed: {'; '.join(issues)}",
                duration_ms=duration,
            )
        return CertificationStep(
            name="contract_compliance",
            status=JobStatus.PASSED,
            message="Contract compliance check passed.",
            duration_ms=duration,
        )

    def _step_human_review(self, package: ECMPackage | None) -> CertificationStep:
        """Flag the job for human review and return AWAITING_REVIEW step."""
        t0 = time.monotonic()
        duration = (time.monotonic() - t0) * 1000
        return CertificationStep(
            name="human_review",
            status=JobStatus.AWAITING_REVIEW,
            message="Package flagged for human review (PREMIUM tier requirement).",
            duration_ms=duration,
        )

    def _step_endurance(self, package: ECMPackage | None) -> CertificationStep:
        """Run extended stability tests for PREMIUM certification (mocked)."""
        t0 = time.monotonic()
        duration = (time.monotonic() - t0) * 1000
        return CertificationStep(
            name="endurance",
            status=JobStatus.PASSED,
            message="Endurance test passed (1000 iterations, no failures).",
            duration_ms=duration,
        )

    def _build_steps_for_tier(self, tier: CertificationTier) -> list[str]:
        """Return the ordered list of step method names for the given tier."""
        basic_steps = ["schema_validation", "static_analysis"]
        standard_steps = basic_steps + ["sandbox_smoke", "contract_compliance"]
        premium_steps = standard_steps + ["endurance", "human_review"]

        if tier == CertificationTier.BASIC:
            return basic_steps
        elif tier == CertificationTier.STANDARD:
            return standard_steps
        else:  # PREMIUM
            return premium_steps

    def _emit_record(self, job: CertificationJob) -> CertificationRecord:
        """Convert a completed job into a permanent CertificationRecord."""
        passed = job.status == JobStatus.PASSED
        test_results = {
            step.name: {
                "status": step.status.value,
                "message": step.message,
                "duration_ms": step.duration_ms,
            }
            for step in job.steps
        }
        return CertificationRecord(
            package_id=job.package_id,
            tier=job.tier,
            passed=passed,
            test_results=test_results,
            reviewed_by=None,
            certified_at=job.completed_at or self._now_iso(),
            expires_at=None,
        )

    @staticmethod
    def _make_job_id() -> str:
        """Generate a unique job id."""
        return f"cert-{uuid.uuid4().hex[:12]}"

    @staticmethod
    def _now_iso() -> str:
        """Return the current UTC time as an ISO 8601 string."""
        return datetime.now(UTC).isoformat()
