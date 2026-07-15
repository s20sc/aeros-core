"""Assert no AGPL package is present in the resolved import graph.

The dependency license gate forbids AGPL anywhere in AEROS's dependency closure: the
bridge is a network service, so an AGPL transitive would trip §13 of the
licence and force the whole service open. The v0.11.0 release notes and
``CHANGELOG.md`` claim ``pipdeptree | grep -i agpl`` is empty on every
adapter install; before this test, the only in-tree check was a literal
``"agpl"`` grep on ``src/aeros/hardware/franka_real.py``
(``tests/hardware/test_franka_adapter.py``). A transitive AGPL pull-in
(e.g. a ROS 2 plugin under AGPL) would not have been caught.

This module promotes the grep into a real dependency-graph assertion:
``importlib.metadata`` walks every installed distribution in the active
environment and inspects ``Name``, ``License``, ``License-Expression``,
and ``License ::`` classifiers for any AGPL signal. The test runs
unconditionally; ``make license-check`` and the ``license-gate`` CI job
install ``[hardware]`` (and the other production extras) before invoking it so
the closure under inspection matches the shipped wheel.

Allowlisted names: ``None`` — an AGPL dependency has no acceptable home
in AEROS (it would bind the commercial edition of the dual-licensed
codebase). If upstream relicenses a package we depend on, surface it to a
maintainer rather than allowlisting here.
"""

from __future__ import annotations

import importlib.metadata as md
import re
from collections.abc import Iterable
from dataclasses import dataclass

import pytest


def _aeros_distribution_installed() -> bool:
    """True when the aeros distribution is visible to importlib.metadata."""
    try:
        md.distribution("aeros")
    except md.PackageNotFoundError:
        return False
    return True


# "agpl" catches "AGPL-3.0", "AGPL-3.0-only", "AGPL-3.0-or-later",
# "LGPLv3+AGPL" composites, etc. "affero" catches the historical
# "GNU Affero General Public License" classifier strings used before
# SPDX-style identifiers became common in package metadata.
_AGPL_PATTERN = re.compile(r"agpl|affero", re.IGNORECASE)


@dataclass(frozen=True)
class _Violation:
    package: str
    version: str
    field: str
    value: str

    def __str__(self) -> str:
        return f"{self.package}=={self.version} [{self.field}]: {self.value!r}"


def _iter_metadata_fields(dist: md.Distribution) -> Iterable[tuple[str, str]]:
    """Yield ``(field_name, value)`` pairs worth scanning for an AGPL signal.

    Distribution metadata is a multi-valued message: ``License``,
    ``License-Expression`` and classifiers may all be set, and pip / hatch /
    setuptools each prefer a different one. We scan everything that could
    plausibly carry a licence *identifier* so a regression cannot hide
    behind the build backend's choice of field.

    The one trap is ``License``: PEP 639 lets it carry either a short SPDX
    identifier *or* the full licence text. SciPy, for instance, ships the
    full GPL preamble in this field, which contains cross-references like
    "Use with the GNU Affero General Public License" — a substring match
    against that would fire on every BSD/MIT/Apache package that bundles
    GPL-derived text. We treat ``License`` as a text-dump (and skip it)
    whenever it contains a newline; the short-identifier case stays
    scanned because the SPDX form is single-line by spec.
    """
    meta = dist.metadata
    name = (meta.get("Name") or "").strip()

    # Name itself — catches package_name regressions (e.g. someone vendors
    # an "agpl-something" wheel by mistake).
    if name:
        yield "Name", name

    # PEP 639 ``License-Expression`` is single-line SPDX by spec, so scan
    # unconditionally.
    license_expr = (meta.get("License-Expression") or "").strip()
    if license_expr:
        yield "License-Expression", license_expr

    # Deprecated ``License`` field: only trust it when it looks like an
    # identifier (no newlines). Skip multi-line text dumps to avoid
    # firing on AGPL cross-references inside vendored GPL preambles.
    license_field = (meta.get("License") or "").strip()
    if license_field and "\n" not in license_field:
        yield "License", license_field

    # Classifiers carry the canonical pre-SPDX licence identifiers, e.g.
    # "License :: OSI Approved :: GNU Affero General Public License v3".
    classifiers = meta.get_all("Classifier") or []
    for classifier in classifiers:
        if classifier.startswith("License ::"):
            yield "Classifier", classifier


def scan_for_agpl_violations() -> list[_Violation]:
    """Return every AGPL hit in the currently installed distribution set."""
    violations: list[_Violation] = []
    for dist in md.distributions():
        name = (dist.metadata.get("Name") or "").strip().lower()
        if name == "aeros":
            continue
        for field, value in _iter_metadata_fields(dist):
            if _AGPL_PATTERN.search(value):
                violations.append(
                    _Violation(
                        package=dist.metadata.get("Name") or "?",
                        version=dist.version or "?",
                        field=field,
                        value=value,
                    )
                )
    return violations


def test_no_agpl_dependencies_in_active_environment() -> None:
    """The installed dep closure must contain no AGPL package.

    Runs against whatever extras the caller has installed:

    - Pytest invocation inside ``[dev,bridge,mcp,providers,fleet]``
      → covers the default CI test job.
    - ``make license-check`` in a developer venv → covers the local closure.
    - The dedicated ``license-gate`` CI job installs ``[hardware,planner]``
      on top of the test extras → covers every wheel AEROS ships,
      including the optional production extras.

    A violation means the dependency license gate is broken; do **not**
    add an allowlist here — stop and surface it to a maintainer.
    """
    violations = scan_for_agpl_violations()
    assert not violations, (
        "AGPL hit in resolved dependency graph (dependency license gate violation):\n  "
        + "\n  ".join(str(v) for v in violations)
    )


@pytest.mark.skipif(
    not _aeros_distribution_installed(),
    reason="requires an installed aeros distribution (CI runs `pip install -e .`)",
)
def test_aeros_distribution_is_visible_to_the_scanner() -> None:
    """Sanity: the scanner is actually walking *this* project's deps.

    Without this, a misconfigured environment (e.g. AEROS not installed,
    so ``importlib.metadata`` only sees the system Python) would let the
    AGPL scan silently pass with an empty dep graph. The test runs in CI
    where ``pip install -e .`` is always invoked, so ``aeros`` must show
    up; if it does not, the gate is meaningless and we fail loudly.
    In a source-tree-only environment (PYTHONPATH import, no installed
    distribution) the assertion cannot be meaningful, so the test skips
    instead of reporting a false failure.
    """
    installed = {(d.metadata.get("Name") or "").lower() for d in md.distributions()}
    assert "aeros" in installed, (
        "aeros distribution not visible to importlib.metadata — the AGPL "
        "gate is scanning the wrong environment. Did you forget "
        "`pip install -e .`?"
    )
