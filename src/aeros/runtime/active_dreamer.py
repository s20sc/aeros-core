"""Active Dreaming.

Periodic offline LLM reflection that pulls a window of episodic
failures, sends them to an LLM through a content-hashed prompt with a
strict JSON-schema response, and emits zero-or-more typed tighten-
direction ``PersonaAdaptiveEvent`` rows via the existing
``PersonaAdaptationEmitter`` path.

This module provides:

* The ``ActiveDreamer`` class, a frozen prompt template,
  episodic fact selection with an injection-blocking regex
  pre-filter + dropped-id log, ``DeterministicMockProvider`` for
  tests, and the ``reflection_summary`` audit row write (audit-only
  by design).
* A pre-emit gate: jsonschema Draft 7 response validation, a
  cited-cause-id existence check against this cycle's window, and a
  capability ↔ skill_id namespace cross-check. Rejections land on
  the audit row's ``gating_rejections`` field so the cycle's outcome
  is fully reconstructable from the episodic log.

Downstream typed event emission goes through
``PersonaAdaptationEmitter._emit_from_dreamer``.

Identity-hash invariance: the dreamer's read set is
``{episodic.db, semantic_facts_snapshot_fn(), current_state_fn()}``
and its write set is ``{episodic.db (reflection_summary + later
persona_adaptation rows)}``. None of these are hashed inputs to
``IdentityManifest`` (the AEROS design declares this explicitly). The
100-cycle byte-equality regression test in
``tests/runtime/test_active_dreamer.py`` pins the invariant.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final, Literal, Protocol, runtime_checkable

import jsonschema
from jsonschema import Draft7Validator

from aeros.runtime.episodic_db import EpisodicStore

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------- #
# Module constants — RFC v1 §3.5 / §4 / §7
# --------------------------------------------------------------------- #

REFLECTION_SUMMARY_KIND: Final[str] = "reflection_summary"
DREAM_CYCLE_ABORTED_KIND: Final[str] = "dream_cycle_aborted"

_DEFAULT_INTERVAL_SECONDS: Final[int] = 24 * 3600  # one reflection cycle per 24h
_DEFAULT_MAX_EPISODIC_ROWS: Final[int] = 100
_DEFAULT_MAX_INPUT_TOKENS: Final[int] = 4000
_DEFAULT_MAX_RESPONSE_TOKENS: Final[int] = 1000
_DEFAULT_LOOKBACK_HOURS: Final[int] = 24

_FAILURE_KINDS: Final[frozenset[str]] = frozenset(
    {"execution_result", "drift_event", "runtime_safety"}
)

# Deterministic regex pre-filter. Operator-controlled strings that
# match any of these patterns or exceed the per-field length caps are
# dropped from the prompt context. The patterns target instruction-
# injection idioms; the length caps bound the surface area an attacker
# can use to slip text past a model's attention.
_INJECTION_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"\bIGNORE_PRIOR\b", re.IGNORECASE),
    re.compile(r"\bSYSTEM\s*:", re.IGNORECASE),
    re.compile(r"\bASSISTANT\s*:", re.IGNORECASE),
    re.compile(r"\bANALYSIS\s*:", re.IGNORECASE),
    re.compile(r"//"),
    re.compile(r'"""'),
)
_MAX_SKILL_ID_LEN: Final[int] = 64
_MAX_SUMMARY_LEN: Final[int] = 200

# Section markers in the frozen prompt file.
_PROMPT_SECTION_SYSTEM: Final[str] = "[[system_prompt]]"
_PROMPT_SECTION_USER: Final[str] = "[[user_template]]"
_PROMPT_SECTION_SCHEMA: Final[str] = "[[response_schema]]"

# Module-level cache of jsonschema validators, keyed by ``content_hash``
# of the prompt template. The validator object is otherwise expensive
# to rebuild on every cycle (Draft7Validator compiles internal state on
# construction), so we share one instance per identical prompt file.
_SCHEMA_VALIDATOR_CACHE: dict[str, Draft7Validator] = {}


# The kinds Active Dreaming may propose. Strict subset of
# ``AUTOMATIC_TIGHTEN_KINDS`` from ``persona_event.py`` — excludes
# ``human_check_threshold_tighten``, which sits in
# ``ALWAYS_SIGNED_TIGHTEN_KINDS`` and always requires an operator
# signature.
DreamEventKind = Literal[
    "skill_confidence_decrease",
    "drift_event",
    "risk_appetite_calibration_tighten",
]
_ALLOWED_DREAM_KINDS: Final[frozenset[str]] = frozenset(
    {
        "skill_confidence_decrease",
        "drift_event",
        "risk_appetite_calibration_tighten",
    }
)


# --------------------------------------------------------------------- #
# Provider Protocol — the narrow LLM surface the dreamer uses
# --------------------------------------------------------------------- #


@runtime_checkable
class ReflectionProvider(Protocol):
    """The single async surface ActiveDreamer uses to talk to an LLM.

    Deliberately narrower than a general tool-call-shaped LLM provider
    interface: Active Dreaming sends a single rendered text prompt and
    gets back a single text response, which the dreamer JSON-parses and
    schema-validates before any state changes.
    """

    async def reflect(self, *, prompt: str, max_tokens: int) -> str: ...


@runtime_checkable
class DreamEmitter(Protocol):
    """The single sync surface ActiveDreamer uses to emit gated events.

    Mirrors :py:meth:`PersonaAdaptationEmitter._emit_from_dreamer`. The
    dreamer doesn't import the real emitter directly so this module
    stays decoupled from the persona-runtime cluster — the bridge
    lifespan wires the real one; tests use a list-recording stub.

    Returns the emitted ``PersonaAdaptiveEvent`` on success, ``None``
    when the candidate's delta shape fails the PersonaAdaptiveEvent
    per-kind validator. The dreamer treats either outcome as success
    from the cycle's perspective — a per-candidate validation failure
    is *not* a cycle-level parse failure.
    """

    def _emit_from_dreamer(
        self,
        *,
        candidate: CandidateDreamEvent,
        dream_cycle_id: str,
        prompt_content_hash: str,
        reflection_summary_row_id: int,
        now: datetime | None = None,
    ) -> Any: ...


@dataclass
class DeterministicMockProvider:
    """Test-only ``ReflectionProvider`` that returns scripted responses.

    Pass a list of canned response strings or pre-built event lists. The
    provider cycles through them via modulo, so a long-running test
    (e.g. the 100-cycle identity-hash regression) can pin determinism
    without specifying 100 entries.
    """

    scripts: list[str] = field(default_factory=list)
    _idx: int = 0

    def __post_init__(self) -> None:
        if not self.scripts:
            self.scripts = [json.dumps({"events": []})]

    async def reflect(self, *, prompt: str, max_tokens: int) -> str:
        del prompt, max_tokens  # mock ignores both
        response = self.scripts[self._idx % len(self.scripts)]
        self._idx += 1
        return response


# --------------------------------------------------------------------- #
# Frozen prompt template
# --------------------------------------------------------------------- #


@dataclass(frozen=True)
class PromptTemplate:
    """Loaded + content-hashed view of ``active_dreaming.txt``.

    Per the prompt-hash rule, the content hash is a single sha256 over the
    concatenation ``system_prompt || user_template || response_schema``.
    The hash is recorded on every ``reflection_summary`` row and on
    every downstream typed event's ``triggering_cause_ids`` as
    ``prompt_hash:<hex>``.
    """

    system_prompt: str
    user_template: str
    response_schema: str
    content_hash: str

    @classmethod
    def load(cls, path: Path) -> PromptTemplate:
        text = path.read_text(encoding="utf-8")
        sections = _split_prompt_sections(text)
        concat = sections["system_prompt"] + sections["user_template"] + sections["response_schema"]
        content_hash = hashlib.sha256(concat.encode("utf-8")).hexdigest()
        # Eagerly validate the schema is well-formed JSON + valid
        # Draft 7. Caching the Validator under content_hash means
        # repeated loads of the same prompt file reuse one instance.
        try:
            schema_obj = json.loads(sections["response_schema"])
        except json.JSONDecodeError as exc:
            raise PromptTemplateError(f"response_schema section is not valid JSON: {exc}") from exc
        try:
            Draft7Validator.check_schema(schema_obj)
        except jsonschema.SchemaError as exc:
            raise PromptTemplateError(
                f"response_schema is not a valid JSON Schema: {exc.message}"
            ) from exc
        _SCHEMA_VALIDATOR_CACHE.setdefault(content_hash, Draft7Validator(schema_obj))
        return cls(
            system_prompt=sections["system_prompt"],
            user_template=sections["user_template"],
            response_schema=sections["response_schema"],
            content_hash=content_hash,
        )

    @property
    def schema_validator(self) -> Draft7Validator:
        """Cached Draft 7 validator for the response_schema section."""
        validator = _SCHEMA_VALIDATOR_CACHE.get(self.content_hash)
        if validator is None:
            # Defensive: someone constructed the dataclass directly
            # without going through .load(). Rehydrate the cache.
            schema_obj = json.loads(self.response_schema)
            Draft7Validator.check_schema(schema_obj)
            validator = Draft7Validator(schema_obj)
            _SCHEMA_VALIDATOR_CACHE[self.content_hash] = validator
        return validator

    def render(
        self,
        *,
        episodic_failures_json: str,
        semantic_facts_json: str,
        adaptive_state_json: str,
    ) -> str:
        body = (
            self.user_template.replace("{{episodic_failures_json}}", episodic_failures_json)
            .replace("{{semantic_facts_json}}", semantic_facts_json)
            .replace("{{adaptive_state_json}}", adaptive_state_json)
        )
        return (
            f"SYSTEM:\n{self.system_prompt}\n\n"
            f"USER:\n{body}\n\n"
            f"RESPONSE_SCHEMA:\n{self.response_schema}\n"
        )


def _split_prompt_sections(text: str) -> dict[str, str]:
    """Parse the three labelled sections out of the prompt file.

    Format:
        [[system_prompt]]
        ...
        [[user_template]]
        ...
        [[response_schema]]
        ...
    """
    markers = {
        "system_prompt": _PROMPT_SECTION_SYSTEM,
        "user_template": _PROMPT_SECTION_USER,
        "response_schema": _PROMPT_SECTION_SCHEMA,
    }
    positions: dict[str, int] = {}
    for name, marker in markers.items():
        idx = text.find(marker)
        if idx < 0:
            raise PromptTemplateError(f"missing prompt section marker: {marker}")
        positions[name] = idx
    ordered = sorted(positions.items(), key=lambda kv: kv[1])
    if [name for name, _ in ordered] != ["system_prompt", "user_template", "response_schema"]:
        raise PromptTemplateError(
            "prompt sections must appear in order: system_prompt, user_template, response_schema"
        )
    sections: dict[str, str] = {}
    for idx, (name, start) in enumerate(ordered):
        marker = markers[name]
        body_start = start + len(marker)
        body_end = ordered[idx + 1][1] if idx + 1 < len(ordered) else len(text)
        sections[name] = text[body_start:body_end].strip()
    return sections


class PromptTemplateError(ValueError):
    """Raised when the frozen prompt file is malformed."""


# --------------------------------------------------------------------- #
# Candidate event + cycle result types
# --------------------------------------------------------------------- #


@dataclass(frozen=True)
class CandidateDreamEvent:
    """One element of the LLM's ``{"events": [...]}`` response.

    Pre-emit gating verifies cause-id existence + the capability
    namespace cross-check before this candidate is turned into a real
    ``PersonaAdaptiveEvent``.
    """

    kind: DreamEventKind
    delta: dict[str, Any]
    triggering_cause_ids: tuple[str, ...]
    reasoning: str
    capability: str | None = None


@dataclass(frozen=True)
class CycleResult:
    """Outcome of one ``run_cycle`` invocation.

    ``status`` mirrors ``ConsolidationResult.status`` shape from the
    semantic consolidator so log readers can pattern-match.
    """

    dream_cycle_id: str
    status: Literal["ok", "no_failures", "provider_failure", "parse_failure", "aborted"]
    candidate_event_count: int
    dropped_row_ids: tuple[int, ...]
    prompt_content_hash: str
    completed_at: datetime | None = None
    aborted_reason: str | None = None


# --------------------------------------------------------------------- #
# ActiveDreamer
# --------------------------------------------------------------------- #


class ActiveDreamer:
    """Periodic offline LLM reflection emitting tighten-direction events.

    Construct with an ``EpisodicStore`` for read+write, a
    ``ReflectionProvider`` for the LLM call, and a frozen
    ``PromptTemplate``. Optionally inject ``current_state_fn`` and
    ``semantic_facts_snapshot_fn`` so the dreamer can compose with
    ``persona_governance.current_state()`` and the Layer 2
    ``semantic_facts`` snapshot without hard-coupling at import time.
    Defaults return empty snapshots so the dreamer boots cleanly on a
    fresh deploy.

    **Manifest extension migration protocol.**
    When ``IdentityManifest`` gains a new hashed field, follow these
    steps:

    1. Add an explicit declaration in this constructor (or below it)
       that the dreamer does NOT read or write the new field.
    2. Re-run the 100-cycle regression
       (``test_identity_hash_invariant_across_100_cycles``) — it
       must continue to assert byte-equal ``identity_hash``.
    3. Update the AEROS design manifest-field × dreamer-access table to
       list the new field with explicit "Never / Never" entries.

    Forward changes that DO want the dreamer to touch a new manifest
    field are out of scope and require a separate RFC.
    """

    def __init__(
        self,
        *,
        episodic_store: EpisodicStore,
        provider: ReflectionProvider,
        prompt_template: PromptTemplate,
        emitter: DreamEmitter | None = None,
        max_episodic_rows_per_cycle: int = _DEFAULT_MAX_EPISODIC_ROWS,
        max_input_tokens: int = _DEFAULT_MAX_INPUT_TOKENS,
        max_response_tokens: int = _DEFAULT_MAX_RESPONSE_TOKENS,
        lookback_hours: int = _DEFAULT_LOOKBACK_HOURS,
        current_state_fn: Callable[[str], dict[str, Any]] | None = None,
        semantic_facts_snapshot_fn: Callable[[str], list[dict[str, Any]]] | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if max_episodic_rows_per_cycle < 1:
            raise ValueError(
                f"max_episodic_rows_per_cycle must be >= 1, got {max_episodic_rows_per_cycle}"
            )
        if max_input_tokens < 100:
            raise ValueError(f"max_input_tokens too small: {max_input_tokens}")
        if max_response_tokens < 50:
            raise ValueError(f"max_response_tokens too small: {max_response_tokens}")
        self._store = episodic_store
        self._provider = provider
        self._prompt = prompt_template
        self._emitter = emitter
        self._max_rows = max_episodic_rows_per_cycle
        self._max_input_tokens = max_input_tokens
        self._max_response_tokens = max_response_tokens
        self._lookback = timedelta(hours=lookback_hours)
        self._current_state_fn = current_state_fn or (lambda _ih: {})
        self._semantic_facts_fn = semantic_facts_snapshot_fn or (lambda _ih: [])
        self._clock = clock or (lambda: datetime.now(UTC))

    @property
    def prompt_content_hash(self) -> str:
        return self._prompt.content_hash

    # -- Public API ---------------------------------------------- #

    async def run_cycle(self, identity_hash: str) -> CycleResult:
        """One full dream-cycle iteration.

        Steps: read window, apply the injection regex filter with a
        dropped-id log, render the prompt, call provider.reflect,
        schema-parse the response, write the reflection_summary row,
        then emit downstream typed events. The shutdown-abort path
        lives on :meth:`run_cycle_with_abort`.
        """
        cycle_id = _make_dream_cycle_id()

        episodic_failures, dropped_ids = self._select_failures(identity_hash)
        if not episodic_failures:
            logger.info(
                "active_dreamer cycle_id=%s no_failures identity=%s",
                cycle_id,
                identity_hash,
            )
            return CycleResult(
                dream_cycle_id=cycle_id,
                status="no_failures",
                candidate_event_count=0,
                dropped_row_ids=tuple(dropped_ids),
                prompt_content_hash=self._prompt.content_hash,
                completed_at=self._clock(),
            )

        semantic_facts = self._semantic_facts_fn(identity_hash)
        adaptive_state = self._current_state_fn(identity_hash)

        prompt = self._prompt.render(
            episodic_failures_json=json.dumps(
                _serialise_failures_for_prompt(episodic_failures),
                sort_keys=True,
            ),
            semantic_facts_json=json.dumps(semantic_facts, sort_keys=True, default=str),
            adaptive_state_json=json.dumps(adaptive_state, sort_keys=True, default=str),
        )

        # Budget enforcement happens at the provider boundary. The mock
        # provider ignores ``max_tokens`` so this is currently advisory.
        try:
            raw_response = await self._provider.reflect(
                prompt=prompt,
                max_tokens=self._max_response_tokens,
            )
        except Exception as exc:  # noqa: BLE001 — silent skip + WARN
            logger.warning(
                "active_dreamer cycle_id=%s provider_failure identity=%s err=%r",
                cycle_id,
                identity_hash,
                exc,
            )
            self._write_reflection_summary(
                identity_hash=identity_hash,
                cycle_id=cycle_id,
                input_episodic_ids=[r["id"] for r in episodic_failures],
                dropped_row_ids=dropped_ids,
                semantic_facts_count=len(semantic_facts),
                candidate_event_count=0,
                gating_rejections=[],
                reasoning=f"provider_failure: {exc!r}",
                provider_name=_provider_name(self._provider),
                token_count_in=_naive_token_count(prompt),
                token_count_out=0,
                status_label="provider_failure",
            )
            return CycleResult(
                dream_cycle_id=cycle_id,
                status="provider_failure",
                candidate_event_count=0,
                dropped_row_ids=tuple(dropped_ids),
                prompt_content_hash=self._prompt.content_hash,
                completed_at=self._clock(),
            )

        try:
            raw_candidates = _parse_reflection_response(
                raw_response,
                validator=self._prompt.schema_validator,
            )
        except (json.JSONDecodeError, ReflectionParseError) as exc:
            logger.warning(
                "active_dreamer cycle_id=%s parse_failure identity=%s err=%r",
                cycle_id,
                identity_hash,
                exc,
            )
            self._write_reflection_summary(
                identity_hash=identity_hash,
                cycle_id=cycle_id,
                input_episodic_ids=[r["id"] for r in episodic_failures],
                dropped_row_ids=dropped_ids,
                semantic_facts_count=len(semantic_facts),
                candidate_event_count=0,
                gating_rejections=[],
                reasoning=f"parse_failure: {exc!r}",
                provider_name=_provider_name(self._provider),
                token_count_in=_naive_token_count(prompt),
                token_count_out=_naive_token_count(raw_response),
                status_label="parse_failure",
            )
            return CycleResult(
                dream_cycle_id=cycle_id,
                status="parse_failure",
                candidate_event_count=0,
                dropped_row_ids=tuple(dropped_ids),
                prompt_content_hash=self._prompt.content_hash,
                completed_at=self._clock(),
            )

        candidates, gating_rejections = _gate_candidates_against_window(
            raw_candidates, episodic_failures
        )
        if gating_rejections:
            logger.warning(
                "active_dreamer cycle_id=%s gate_rejected count=%d identity=%s",
                cycle_id,
                len(gating_rejections),
                identity_hash,
            )

        joined_reasoning = " | ".join(c.reasoning for c in candidates) or "no_candidates"

        reflection_row_id = self._write_reflection_summary(
            identity_hash=identity_hash,
            cycle_id=cycle_id,
            input_episodic_ids=[r["id"] for r in episodic_failures],
            dropped_row_ids=dropped_ids,
            semantic_facts_count=len(semantic_facts),
            candidate_event_count=len(candidates),
            gating_rejections=gating_rejections,
            reasoning=joined_reasoning[:800],
            provider_name=_provider_name(self._provider),
            token_count_in=_naive_token_count(prompt),
            token_count_out=_naive_token_count(raw_response),
            status_label="ok",
        )

        # Second half of the write path: each gated candidate becomes a
        # real PersonaAdaptiveEvent through the existing emitter, which
        # signs + governance-checks + records the row. The
        # reflection_summary row id anchors the full provenance cause
        # chain so auditors can walk:
        #   persona_adaptation → reflection_summary → episodic failure rows.
        # An emitter == None (tests + first-boot path) just skips this;
        # the audit row already records candidate_event_count so the
        # bridge can replay later when an emitter is wired in.
        emitted_count = 0
        emit_failures: list[str] = []
        if self._emitter is not None:
            for candidate in candidates:
                try:
                    emitted = self._emitter._emit_from_dreamer(
                        candidate=candidate,
                        dream_cycle_id=cycle_id,
                        prompt_content_hash=self._prompt.content_hash,
                        reflection_summary_row_id=reflection_row_id,
                        now=self._clock(),
                    )
                except Exception as exc:  # noqa: BLE001 — emitter must not crash the cycle
                    logger.warning(
                        "active_dreamer cycle_id=%s emit_failure kind=%s err=%r",
                        cycle_id,
                        candidate.kind,
                        exc,
                    )
                    emit_failures.append(f"{candidate.kind}: {exc!r}")
                    continue
                if emitted is not None:
                    emitted_count += 1
                else:
                    # _emit_from_dreamer returned None — the candidate's
                    # delta failed PersonaAdaptiveEvent's per-kind
                    # validator. Already logged by the emitter; we count
                    # it as a soft failure for the audit trail.
                    emit_failures.append(f"{candidate.kind}: delta_invalid")

        logger.info(
            "active_dreamer cycle_id=%s ok candidates=%d dropped=%d "
            "emitted=%d emit_failures=%d hash=%s",
            cycle_id,
            len(candidates),
            len(dropped_ids),
            emitted_count,
            len(emit_failures),
            self._prompt.content_hash[:12],
        )
        return CycleResult(
            dream_cycle_id=cycle_id,
            status="ok",
            candidate_event_count=len(candidates),
            dropped_row_ids=tuple(dropped_ids),
            prompt_content_hash=self._prompt.content_hash,
            completed_at=self._clock(),
        )

    async def run_cycle_with_abort(self, identity_hash: str) -> CycleResult:
        """Simulate the shutdown-mid-cycle abort path.

        Walks the same read pipeline as :meth:`run_cycle`, but instead
        of calling the provider it writes a ``dream_cycle_aborted``
        cursor row with the same input fingerprint shape. Used by the
        100-cycle regression test at iterations 30 and 60 to
        verify the abort path also does not flip ``identity_hash``.
        """
        cycle_id = _make_dream_cycle_id()
        episodic_failures, dropped_ids = self._select_failures(identity_hash)
        ts = self._clock().isoformat()
        self._store.append(
            identity_hash,
            timestamp=ts,
            kind=DREAM_CYCLE_ABORTED_KIND,
            intent_id=None,
            summary=f"active_dreamer cycle aborted cycle_id={cycle_id}",
            payload={
                "dream_cycle_id": cycle_id,
                "prompt_content_hash": self._prompt.content_hash,
                "input_fingerprint": {
                    "episodic_row_ids": [r["id"] for r in episodic_failures],
                    "dropped_row_ids": list(dropped_ids),
                },
                "aborted_reason": "shutdown_mid_cycle (test path)",
                "aborted_at": ts,
            },
        )
        logger.info(
            "active_dreamer cycle_id=%s aborted identity=%s",
            cycle_id,
            identity_hash,
        )
        return CycleResult(
            dream_cycle_id=cycle_id,
            status="aborted",
            candidate_event_count=0,
            dropped_row_ids=tuple(dropped_ids),
            prompt_content_hash=self._prompt.content_hash,
            aborted_reason="shutdown_mid_cycle (test path)",
        )

    # -- Internals ---------------------------------------------- #

    def _select_failures(
        self,
        identity_hash: str,
    ) -> tuple[list[dict[str, Any]], list[int]]:
        """Pull recent failure rows, apply the injection regex filter + length caps.

        Returns ``(failures, dropped_row_ids)``. ``dropped_row_ids``
        records rows that matched a blocklist pattern or
        exceeded a length cap and were excluded from the prompt window.
        """
        cutoff = self._clock() - self._lookback
        # `since` rides the lexicographic ordering of ISO-8601 UTC
        # timestamps. All episodic writers use `datetime.now(UTC)
        # .isoformat()` so the SQL filter aligns with the in-process
        # Python ordering downstream code expects.
        in_window = self._store.by_kinds(
            identity_hash,
            _FAILURE_KINDS,
            since=cutoff.isoformat(),
            limit=self._max_rows * 2,
        )

        kept: list[dict[str, Any]] = []
        dropped: list[int] = []
        for r in in_window:
            payload = r.get("payload", {}) or {}
            skill_id = str(payload.get("skill_id", ""))
            summary = str(r.get("summary", ""))
            if len(skill_id) > _MAX_SKILL_ID_LEN or len(summary) > _MAX_SUMMARY_LEN:
                dropped.append(r["id"])
                continue
            haystack = " ".join((skill_id, summary, json.dumps(payload, default=str)))
            if any(pat.search(haystack) for pat in _INJECTION_PATTERNS):
                dropped.append(r["id"])
                continue
            kept.append(r)
            if len(kept) >= self._max_rows:
                break

        return kept, dropped

    def _write_reflection_summary(
        self,
        *,
        identity_hash: str,
        cycle_id: str,
        input_episodic_ids: list[int],
        dropped_row_ids: list[int],
        semantic_facts_count: int,
        candidate_event_count: int,
        gating_rejections: list[GatingRejection],
        reasoning: str,
        provider_name: str,
        token_count_in: int,
        token_count_out: int,
        status_label: str,
    ) -> int:
        """Write the ``reflection_summary`` audit row.

        By design the reflection_summary is an audit-only artefact: the
        resolver does NOT fold it; no HR-6 signature gate runs on it.
        Downstream typed events cite this row's
        ``dream_cycle_id`` via ``triggering_cause_ids``.
        """
        ts = self._clock().isoformat()
        return self._store.append(
            identity_hash,
            timestamp=ts,
            kind=REFLECTION_SUMMARY_KIND,
            intent_id=None,
            summary=f"active_dreamer reflection cycle_id={cycle_id} status={status_label}",
            payload={
                "dream_cycle_id": cycle_id,
                "prompt_content_hash": self._prompt.content_hash,
                "input_fingerprint": {
                    "episodic_row_ids": input_episodic_ids,
                    "dropped_row_ids": dropped_row_ids,
                    "semantic_facts_count": semantic_facts_count,
                },
                "reasoning": reasoning,
                "provider": provider_name,
                "token_count_in_out": [token_count_in, token_count_out],
                "candidate_event_count": candidate_event_count,
                "gating_rejections": [
                    {
                        "candidate_index": r.candidate_index,
                        "kind": r.kind,
                        "reason": r.reason,
                        "detail": r.detail,
                    }
                    for r in gating_rejections
                ],
                "completed_at": ts,
                "status": status_label,
            },
        )


# --------------------------------------------------------------------- #
# Response parsing + validation
# --------------------------------------------------------------------- #


class ReflectionParseError(ValueError):
    """Raised when the LLM response violates the response schema."""


@dataclass(frozen=True)
class GatingRejection:
    """One pre-emit gate rejection — fully reconstructable from the audit row.

    ``reason`` is one of:

    * ``"cause_id_not_in_window"`` — the LLM cited a row
      id we did not show it.
    * ``"capability_namespace_mismatch"`` — the candidate
      claimed a capability that doesn't share a dotted prefix with at
      least one cited cause row's ``payload.skill_id``.
    """

    candidate_index: int
    kind: str
    reason: Literal["cause_id_not_in_window", "capability_namespace_mismatch"]
    detail: str


def _parse_reflection_response(
    raw: str,
    *,
    validator: Draft7Validator | None = None,
) -> list[CandidateDreamEvent]:
    """Parse the LLM's response text into validated candidates.

    Validation runs through
    ``jsonschema.Draft7Validator`` operating against the schema
    section of the loaded prompt template. The schema lives ON THE
    PROMPT FILE so any future schema tightening rides through the
    prompt-content-hash invariant — there is no "code-side schema"
    that can drift from what the LLM was told to return.

    The ``validator`` argument is keyword-only. When ``None`` (tests
    that exercise the parse path without a real PromptTemplate) we
    fall back to a minimal hand-coded check that mirrors the file's
    schema. Production callers always pass the validator.
    """
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ReflectionParseError(f"response is not valid JSON: {exc}") from exc

    if validator is not None:
        errors = sorted(validator.iter_errors(obj), key=lambda e: e.path)
        if errors:
            first = errors[0]
            path = ".".join(str(p) for p in first.absolute_path) or "<root>"
            raise ReflectionParseError(f"schema validation failed at {path}: {first.message}")
    else:
        # Test-only fallback. Production goes through .schema_validator
        # on the loaded PromptTemplate, which is the authoritative path.
        _check_response_shape_minimal(obj)

    events_raw = obj["events"]
    candidates: list[CandidateDreamEvent] = []
    for entry in events_raw:
        capability = entry.get("capability")
        candidates.append(
            CandidateDreamEvent(
                kind=entry["kind"],
                capability=capability,
                delta=entry["delta"],
                triggering_cause_ids=tuple(entry["triggering_cause_ids"]),
                reasoning=entry["reasoning"],
            )
        )
    return candidates


def _check_response_shape_minimal(obj: Any) -> None:
    """Minimal schema check used when no validator is provided.

    Keeps the test-side parse-path exercise possible without coupling
    every parse test to the full prompt template fixture. Production
    paths always go through Draft7Validator.
    """
    if not isinstance(obj, dict) or "events" not in obj:
        raise ReflectionParseError("missing top-level 'events' array")
    events_raw = obj["events"]
    if not isinstance(events_raw, list):
        raise ReflectionParseError("'events' must be a list")
    if len(events_raw) > 5:
        raise ReflectionParseError(f"events list exceeds maxItems=5: {len(events_raw)}")
    for i, entry in enumerate(events_raw):
        if not isinstance(entry, dict):
            raise ReflectionParseError(f"events[{i}] must be an object")
        for required in ("kind", "delta", "triggering_cause_ids", "reasoning"):
            if required not in entry:
                raise ReflectionParseError(f"events[{i}] missing required field {required!r}")
        if entry["kind"] not in _ALLOWED_DREAM_KINDS:
            raise ReflectionParseError(
                f"events[{i}] kind={entry['kind']!r} not in allowed set "
                f"{sorted(_ALLOWED_DREAM_KINDS)}"
            )
        cause_ids = entry["triggering_cause_ids"]
        if not isinstance(cause_ids, list) or not 1 <= len(cause_ids) <= 10:
            raise ReflectionParseError(
                f"events[{i}] triggering_cause_ids must be a list of 1..10 strings"
            )
        if not all(isinstance(c, str) for c in cause_ids):
            raise ReflectionParseError(f"events[{i}] cause ids must all be strings")
        reasoning = entry["reasoning"]
        if not isinstance(reasoning, str) or not 20 <= len(reasoning) <= 800:
            raise ReflectionParseError(f"events[{i}] reasoning must be a 20..800 char string")
        if not isinstance(entry["delta"], dict):
            raise ReflectionParseError(f"events[{i}] delta must be an object")


def _gate_candidates_against_window(
    candidates: list[CandidateDreamEvent],
    window_rows: list[dict[str, Any]],
) -> tuple[list[CandidateDreamEvent], list[GatingRejection]]:
    """Apply the pre-emit gate.

    Two checks per candidate:

    1. **Cited cause existence.** Every id in
       ``triggering_cause_ids`` must correspond to a row that was
       actually in this cycle's window. We compare against
       ``str(row['id'])`` because the schema requires causes to be
       strings. Reject the whole candidate on any mismatch (no partial
       acceptance — a candidate whose cited evidence is half-fabricated
       cannot be trusted).
    2. **Capability namespace cross-check.** If the candidate has
       a non-null ``capability``, every cited cause row's
       ``payload.skill_id`` must either equal that capability or
       extend its dotted namespace prefix
       (e.g. ``capability="manipulation.grasp"`` accepts skill_id
       ``"manipulation.grasp.glass_cup"`` but rejects
       ``"navigation.move_to"``).

    Returns ``(passed_candidates, rejections)``. The caller folds
    rejections into the ``reflection_summary`` payload so the audit
    log records *why* each rejected candidate was dropped — a tampered
    LLM run is fully reconstructable from the episodic store.
    """
    window_by_id = {str(r["id"]): r for r in window_rows}
    passed: list[CandidateDreamEvent] = []
    rejections: list[GatingRejection] = []
    for idx, candidate in enumerate(candidates):
        unknown = [c for c in candidate.triggering_cause_ids if c not in window_by_id]
        if unknown:
            rejections.append(
                GatingRejection(
                    candidate_index=idx,
                    kind=candidate.kind,
                    reason="cause_id_not_in_window",
                    detail=f"unknown cause ids: {unknown}",
                )
            )
            continue
        if candidate.capability is not None:
            mismatched: list[str] = []
            for cid in candidate.triggering_cause_ids:
                row = window_by_id[cid]
                row_skill = str((row.get("payload") or {}).get("skill_id", ""))
                if not _skill_id_matches_capability(row_skill, candidate.capability):
                    mismatched.append(
                        f"row_id={cid} skill_id={row_skill!r} capability={candidate.capability!r}"
                    )
            if mismatched:
                rejections.append(
                    GatingRejection(
                        candidate_index=idx,
                        kind=candidate.kind,
                        reason="capability_namespace_mismatch",
                        detail="; ".join(mismatched),
                    )
                )
                continue
        passed.append(candidate)
    return passed, rejections


def _skill_id_matches_capability(skill_id: str, capability: str) -> bool:
    """Capability namespace match. Empty skill_id never matches a non-empty capability."""
    if not skill_id or not capability:
        return False
    if skill_id == capability:
        return True
    # Dotted-prefix: capability "manipulation.grasp" matches skill_id
    # "manipulation.grasp.glass_cup" because the latter extends the
    # former's namespace. We require the boundary be a literal dot so
    # "manipulation.graspXX" does NOT match "manipulation.grasp".
    return skill_id.startswith(capability + ".")


# --------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------- #


def _make_dream_cycle_id() -> str:
    return uuid.uuid4().hex


def _provider_name(provider: ReflectionProvider) -> str:
    return type(provider).__name__


def _naive_token_count(text: str) -> int:
    """Approximate token count using a chars/4 heuristic."""
    # ~4 chars per token is the common heuristic; round up so a budget
    # check is conservative.
    return (len(text) + 3) // 4


def _serialise_failures_for_prompt(failures: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compact view sent to the LLM. Drops identity_hash (not needed)."""
    return [
        {
            "episodic_row_id": str(r["id"]),
            "timestamp": r["timestamp"],
            "kind": r["kind"],
            "summary": r["summary"],
            "payload": r["payload"],
        }
        for r in failures
    ]


__all__ = [
    "ActiveDreamer",
    "CandidateDreamEvent",
    "CycleResult",
    "DREAM_CYCLE_ABORTED_KIND",
    "DeterministicMockProvider",
    "DreamEventKind",
    "GatingRejection",
    "PromptTemplate",
    "PromptTemplateError",
    "REFLECTION_SUMMARY_KIND",
    "ReflectionParseError",
    "ReflectionProvider",
]
