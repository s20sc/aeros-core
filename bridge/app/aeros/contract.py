"""ContractChecker — Gate 3 of the AEROS bridge decision pipeline.

Verifies each requested capability against its registered ECM contract.

The contract-enforcement layer introduces a 6-dimensional internal view of each
ECM contract (Sig / Beh / Res / Perm / Rec / Ver). The view is a stable shape
the per-dimension checks consume; ECM JSON files keep the legacy
field layout (`preconditions`, `required_sensors`, `risk_profile`,
`recovery_actions`, `timeout_seconds`, `contract_version`) and are translated
once at construction time. This avoids a flag-day rewrite of every contract
JSON while letting the checker reason about contracts in the canonical
6-dimensional language defined in `aeros.providers.contract`.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.version import InvalidVersion, Version

from aeros.providers.types import ProposedSkill
from bridge.schemas.aeros_decision import ContractCheckResult

logger = logging.getLogger(__name__)

_DEFAULT_CONTRACTS_DIR = str(Path(__file__).parent.parent.parent / "configs" / "contracts")

_RISK_LEVELS: dict[str, int] = {"low": 1, "medium": 2, "high": 3, "critical": 4}


RiskLevel = Literal["low", "medium", "high", "critical"]


@dataclass(frozen=True)
class _ParameterSpec:
    """Declared bounds for one parameter the ECM consumes.

    Every parameter the ECM reads from `skill.parameters` must be
    declared here so Gate 3 can validate it. Parameters absent from the
    contract would bypass validation entirely — declaring them closes
    that silent gate-bypass.
    """

    name: str
    type: str  # "number" | "string" | "boolean"
    required: bool = False
    minimum: float | None = None
    maximum: float | None = None
    enum: tuple[str, ...] | None = None


@dataclass(frozen=True)
class _ECMContractView:
    """Internal 6-dimensional view of one ECM contract declaration.

    Built once per contract at ContractChecker construction time. Each
    dimension exposes only the fields the legacy ECM JSON actually carries;
    dimensions whose fields are missing in the JSON resolve to permissive
    defaults (empty frozensets, None) so a planner that omits the matching
    ContractAssertion field is not penalised.
    """

    capability: str
    ecm_name: str
    contract_version: str

    # Sig
    timeout_ms: int | None
    # Sig: per-parameter type + bounds the ECM consumes. Empty
    # mapping means the contract makes no parameter claims and Gate 3
    # falls back to its prior name-presence-only semantics.
    parameters: tuple[_ParameterSpec, ...] = ()

    # Beh
    preconditions: frozenset[str] = frozenset()
    postconditions: frozenset[str] = frozenset()

    # Res
    required_sensors: frozenset[str] = frozenset()
    required_actuators: frozenset[str] = frozenset()

    # Perm
    default_risk_level: RiskLevel | None = None

    # Rec
    recovery_actions: frozenset[str] = frozenset()

    # Raw payload retained so the checker can still answer questions the
    # 6-dimensional view does not yet model (e.g. risk-escalation triggers).
    raw: dict = field(default_factory=dict)

    @property
    def default_risk_score(self) -> int:
        """Numeric rank of the default risk level, 0 if unspecified."""
        if self.default_risk_level is None:
            return 0
        return _RISK_LEVELS.get(self.default_risk_level, 0)


def _normalise_risk_level(value: object) -> RiskLevel | None:
    """Coerce an arbitrary JSON value to one of the 4 allowed risk strings.

    Returns None for unrecognised values rather than raising — a malformed
    risk_profile in one ECM JSON should not break loading the rest of the
    registry. The Perm-dimension check treats None as "no claim".
    """
    if not isinstance(value, str):
        return None
    lowered = value.lower()
    if lowered in _RISK_LEVELS:
        return lowered  # type: ignore[return-value]
    return None


_ALLOWED_PARAM_TYPES = ("number", "string", "boolean")


def _check_parameter_value(spec: "_ParameterSpec", value: object) -> str | None:
    """Validate one planner-supplied parameter against its declared spec.

    Returns a `sig.parameters: …` failure string, or None on success.
    Bool is rejected as a number even though `bool` is a subclass of `int`
    in Python — a planner sending `x=True` is almost certainly a type bug,
    not a 0-or-1 coordinate.
    """
    if spec.type == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return (
                f"sig.parameters: '{spec.name}' expected number, "
                f"got {type(value).__name__}"
            )
        numeric = float(value)
        if spec.minimum is not None and numeric < spec.minimum:
            return (
                f"sig.parameters: '{spec.name}'={numeric:g} below "
                f"declared min {spec.minimum:g}"
            )
        if spec.maximum is not None and numeric > spec.maximum:
            return (
                f"sig.parameters: '{spec.name}'={numeric:g} above "
                f"declared max {spec.maximum:g}"
            )
        return None
    if spec.type == "string":
        if not isinstance(value, str):
            return (
                f"sig.parameters: '{spec.name}' expected string, "
                f"got {type(value).__name__}"
            )
        if spec.enum is not None and value not in spec.enum:
            return (
                f"sig.parameters: '{spec.name}'={value!r} not in declared "
                f"enum {list(spec.enum)}"
            )
        return None
    if spec.type == "boolean":
        if not isinstance(value, bool):
            return (
                f"sig.parameters: '{spec.name}' expected boolean, "
                f"got {type(value).__name__}"
            )
        return None
    return None


def _build_parameter_specs(payload: object) -> tuple[_ParameterSpec, ...]:
    """Translate the contract JSON `parameters` mapping into _ParameterSpec tuples.

    A malformed entry (missing type, unknown type, non-numeric bound)
    is silently dropped — partial declarations should not break loading. The
    same defensive posture as the rest of `_build_view`.
    """
    if not isinstance(payload, dict):
        return ()
    specs: list[_ParameterSpec] = []
    for raw_name, raw_spec in payload.items():
        if not isinstance(raw_name, str) or not isinstance(raw_spec, dict):
            continue
        ptype = raw_spec.get("type")
        if ptype not in _ALLOWED_PARAM_TYPES:
            logger.warning(
                "parameter %r has unknown type %r — skipping", raw_name, ptype,
            )
            continue
        minimum = raw_spec.get("min")
        maximum = raw_spec.get("max")
        enum_raw = raw_spec.get("enum")
        enum: tuple[str, ...] | None = None
        if isinstance(enum_raw, list) and enum_raw:
            enum = tuple(str(v) for v in enum_raw)
        specs.append(
            _ParameterSpec(
                name=raw_name,
                type=ptype,
                required=bool(raw_spec.get("required", False)),
                minimum=float(minimum) if isinstance(minimum, (int, float)) else None,
                maximum=float(maximum) if isinstance(maximum, (int, float)) else None,
                enum=enum,
            ),
        )
    return tuple(specs)


def _build_view(contract: dict) -> _ECMContractView:
    """Translate one ECM contract JSON dict into the 6-dimensional view.

    The JSON layout follows the legacy contract format. Missing fields resolve to
    permissive defaults (None / empty frozenset) so a partial contract still
    loads cleanly.
    """
    timeout_seconds = contract.get("timeout_seconds")
    timeout_ms: int | None
    if isinstance(timeout_seconds, (int, float)) and timeout_seconds >= 0:
        timeout_ms = int(timeout_seconds * 1000)
    else:
        timeout_ms = None

    preconditions = contract.get("preconditions") or {}
    postconditions = contract.get("postconditions") or {}
    risk_profile = contract.get("risk_profile") or {}

    def _str_set(value: object) -> frozenset[str]:
        # Reject strings up front: frozenset("abc") splits into characters.
        if not isinstance(value, list):
            return frozenset()
        return frozenset(str(item) for item in value if isinstance(item, str))

    return _ECMContractView(
        capability=str(contract.get("capability", "unknown")),
        ecm_name=str(contract.get("ecm_name", "unknown")),
        contract_version=str(contract.get("contract_version", "0.0.0")),
        timeout_ms=timeout_ms,
        parameters=_build_parameter_specs(contract.get("parameters")),
        preconditions=frozenset(preconditions.keys() if isinstance(preconditions, dict) else []),
        postconditions=frozenset(
            postconditions.keys() if isinstance(postconditions, dict) else []
        ),
        required_sensors=_str_set(contract.get("required_sensors")),
        required_actuators=_str_set(contract.get("required_actuators")),
        default_risk_level=_normalise_risk_level(risk_profile.get("default_risk_level")),
        recovery_actions=_str_set(contract.get("recovery_actions")),
        raw=dict(contract),
    )


def _load_contracts_from_dir(directory: str) -> dict[str, dict]:
    """Load all JSON contract files from a directory, keyed by capability name."""
    contracts: dict[str, dict] = {}
    for path in Path(directory).glob("*.json"):
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        capability = data.get("capability")
        if capability:
            contracts[capability] = data
            logger.debug("Loaded contract for capability: %s", capability)
    return contracts


class ContractChecker:
    """Checks requested capabilities against the ECM contract registry.

    Contracts are loaded at construction time from JSON files in the contracts
    directory. Any capability without a registered contract is marked incompatible.
    """

    def __init__(self, contracts: dict[str, dict] | None = None) -> None:
        if contracts is not None:
            self._contracts = contracts
        else:
            self._contracts = _load_contracts_from_dir(_DEFAULT_CONTRACTS_DIR)
        self._views: dict[str, _ECMContractView] = {
            cap: _build_view(payload) for cap, payload in self._contracts.items()
        }
        logger.info(
            "ContractChecker loaded contracts for: %s",
            list(self._contracts.keys()),
        )

    def view(self, capability: str) -> _ECMContractView | None:
        """Return the 6-dimensional view of a registered capability, or None."""
        return self._views.get(capability)

    def check_skill(self, skill: ProposedSkill) -> list[str]:
        """Run the 6-dimensional contract check for one proposed skill.

        Returns a list of failure messages (one per violated dimension);
        an empty list means the skill's contract claim is compatible with
        the ECM's declared contract on every dimension that has a claim.

        This implementation covers all six dimensions:
        Sig, Beh, Res, Perm, Rec, Ver.

        Hard failures vs. review signals:
        * check_skill returns hard failures only — anything that should
          deny the intent. Soft signals (breaking_changes, resource_change,
          policy_change in the Ver dimension) do not deny on their own;
          they should escalate the verdict to require_human_review. Use
          review_signals(skill) to retrieve those.

        Skill-level invariants:
        * skill.contract == None  →  no claim, returns [] (compatibility falls
          back to name-presence, handled by check()).
        * capability not registered  →  returns a single 'unregistered' failure
          so callers do not need to call check() in addition for that case.
        """
        view = self._views.get(skill.skill_id)
        if view is None:
            return [f"unregistered: capability '{skill.skill_id}' has no ECM contract"]

        failures: list[str] = []

        # --- Sig dimension: validate skill.parameters against the
        # ECM's declared parameter bounds. Independent of `claim` because
        # the planner can omit a ContractAssertion entirely yet still send
        # parameters; bypassing validation in that case was the silent gate
        # bypass  closes. ---
        for param_spec in view.parameters:
            value = skill.parameters.get(param_spec.name)
            if value is None:
                if param_spec.required:
                    failures.append(
                        f"sig.parameters: required parameter '{param_spec.name}' missing"
                    )
                continue
            failure = _check_parameter_value(param_spec, value)
            if failure is not None:
                failures.append(failure)

        claim = skill.contract
        if claim is None:
            return failures

        # --- Sig dimension: claimed timeout must not exceed ECM limit ---
        if claim.sig is not None and claim.sig.timeout_ms is not None and view.timeout_ms is not None:
            if claim.sig.timeout_ms > view.timeout_ms:
                failures.append(
                    f"sig.timeout: planner claim {claim.sig.timeout_ms}ms exceeds "
                    f"ECM declared limit {view.timeout_ms}ms"
                )

        # --- Beh dimension: claimed pre/postconditions must be a subset of
        # what the ECM declares. Anything the planner assumes that the ECM
        # has not committed to is a contract violation, not a runtime issue. ---
        if claim.beh is not None:
            extra_pre = set(claim.beh.preconditions) - view.preconditions
            if extra_pre and view.preconditions:  # ECM with empty set = no claim
                failures.append(
                    f"beh.preconditions: planner assumes {sorted(extra_pre)} "
                    f"which the ECM does not declare"
                )
            extra_post = set(claim.beh.postconditions) - view.postconditions
            if extra_post and view.postconditions:
                failures.append(
                    f"beh.postconditions: planner expects {sorted(extra_post)} "
                    f"which the ECM does not guarantee"
                )

        # --- Res dimension: every sensor/actuator the ECM requires must be
        # in the planner's claimed resource set. The planner is allowed to
        # claim additional resources; it is *not* allowed to claim a smaller
        # set than the ECM requires. ---
        if claim.res is not None:
            claimed_sensors = set(claim.res.sensors)
            missing_sensors = view.required_sensors - claimed_sensors
            if missing_sensors and view.required_sensors:
                failures.append(
                    f"res.sensors: planner did not claim required sensors "
                    f"{sorted(missing_sensors)}"
                )
            claimed_actuators = set(claim.res.actuators)
            missing_actuators = view.required_actuators - claimed_actuators
            if missing_actuators and view.required_actuators:
                failures.append(
                    f"res.actuators: planner did not claim required actuators "
                    f"{sorted(missing_actuators)}"
                )

        # --- Perm dimension: planner-claimed risk_level may not understate
        # the ECM's default. If the ECM says this capability is "high"-risk
        # by default, the planner cannot claim "low" — that would mislead
        # the audit and policy gates that consume the claim downstream.
        # The planner IS allowed to claim a higher risk than the ECM
        # declares (e.g. environmental escalation made it more dangerous). ---
        if claim.perm is not None and claim.perm.risk_level is not None:
            claimed_score = _RISK_LEVELS.get(claim.perm.risk_level, 0)
            if view.default_risk_level is not None and claimed_score < view.default_risk_score:
                failures.append(
                    f"perm.risk_level: planner claim '{claim.perm.risk_level}' "
                    f"understates ECM default '{view.default_risk_level}'"
                )

        # --- Rec dimension: every safe_stop_action the planner relies on
        # must be in the ECM's declared recovery_actions. The planner is
        # asserting "if this skill fails I can recover via X"; if the ECM
        # doesn't actually implement X as a recovery path, the assertion is
        # false and the executor would have nowhere to fall back to. ---
        if claim.rec is not None and claim.rec.safe_stop_actions:
            claimed_actions = set(claim.rec.safe_stop_actions)
            unsupported = claimed_actions - view.recovery_actions
            if unsupported and view.recovery_actions:
                failures.append(
                    f"rec.safe_stop_actions: planner relies on "
                    f"{sorted(unsupported)} which the ECM does not provide"
                )

        # --- Ver dimension: ECM's actual contract_version must satisfy the
        # planner's declared compatibility range. If the planner says
        # "I'm written against ECM >=2.0.0,<3.0.0" but the live ECM is
        # 1.0.0, the planner will mis-call the ECM API. Hard failure.
        # Malformed version strings are flagged but do not crash. ---
        if claim.ver is not None and claim.ver.ecm_version_range is not None:
            try:
                spec = SpecifierSet(claim.ver.ecm_version_range)
            except InvalidSpecifier:
                failures.append(
                    f"ver.ecm_version_range: planner sent malformed range "
                    f"'{claim.ver.ecm_version_range}'"
                )
            else:
                try:
                    ecm_version = Version(view.contract_version)
                except InvalidVersion:
                    failures.append(
                        f"ver.ecm_version_range: ECM contract_version "
                        f"'{view.contract_version}' is not a valid semver"
                    )
                else:
                    if ecm_version not in spec:
                        failures.append(
                            f"ver.ecm_version_range: ECM v{view.contract_version} "
                            f"does not satisfy planner range "
                            f"'{claim.ver.ecm_version_range}'"
                        )

        return failures

    def review_signals(self, skill: ProposedSkill) -> list[str]:
        """Return the soft review signals declared by the planner.

        Distinct from check_skill: these flags do NOT deny the intent. They
        indicate the planner believes this invocation touches a breaking
        change, a resource shift, or a policy shift, and the bridge should
        escalate the verdict to require_human_review. The orchestrator
        decides how to combine these with other review triggers.
        """
        claim = skill.contract
        if claim is None or claim.ver is None:
            return []

        signals: list[str] = []
        if claim.ver.breaking_changes:
            signals.append(
                f"ver.breaking_changes: planner declared "
                f"{sorted(claim.ver.breaking_changes)}"
            )
        if claim.ver.resource_change:
            signals.append("ver.resource_change: planner flagged resource shift")
        if claim.ver.policy_change:
            signals.append("ver.policy_change: planner flagged policy shift")
        return signals

    async def check(self, capabilities: list[str]) -> list[ContractCheckResult]:
        """Check each capability against the registry and return compatibility results."""
        results: list[ContractCheckResult] = []

        for cap in capabilities:
            contract = self._contracts.get(cap)
            if contract is None:
                results.append(
                    ContractCheckResult(
                        compatible=False,
                        capability=cap,
                        ecm_name="unknown",
                        version="unknown",
                        reason=f"No contract registered for capability '{cap}'",
                    )
                )
                logger.warning("No contract found for capability: %s", cap)
            else:
                results.append(
                    ContractCheckResult(
                        compatible=True,
                        capability=cap,
                        ecm_name=contract.get("ecm_name", "unknown"),
                        version=contract.get("contract_version", "unknown"),
                        reason="Contract found and compatible",
                    )
                )
                logger.debug("Capability %s is compatible", cap)

        return results
