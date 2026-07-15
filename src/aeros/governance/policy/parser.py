"""PolicyParser: parses YAML policy definitions into PolicySet objects."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Condition expression AST
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LiteralExpr:
    """Boolean literal: true or false."""

    value: bool


@dataclass(frozen=True)
class CompareExpr:
    """Field comparison: field op value."""

    field: str  # e.g. "risk_level", "payload_kg", "sensor_status.camera"
    op: str  # "==" | "!=" | ">" | "<" | ">=" | "<="
    value: str | float | bool


@dataclass(frozen=True)
class LogicalExpr:
    """Logical combination of sub-expressions."""

    op: str  # "and" | "or" | "not"
    children: tuple[ConditionExpr, ...]


# Union type alias for all condition expressions
ConditionExpr = CompareExpr | LogicalExpr | LiteralExpr

_COMPARE_OPS = {"==", "!=", ">=", "<=", ">", "<"}


def _parse_value(raw: str) -> str | float | bool:
    """Parse a raw value token into str, float, or bool."""
    stripped = raw.strip()
    # Boolean literals
    if stripped.lower() == "true":
        return True
    if stripped.lower() == "false":
        return False
    # Quoted string
    if (stripped.startswith("'") and stripped.endswith("'")) or (
        stripped.startswith('"') and stripped.endswith('"')
    ):
        return stripped[1:-1]
    # Numeric
    try:
        return float(stripped)
    except ValueError:
        pass
    # Bare string fallback
    return stripped


def _tokenize(expr: str) -> list[str]:
    """Split expression into tokens, preserving quoted strings as single tokens."""
    tokens: list[str] = []
    current = ""
    in_quote = False
    quote_char = ""

    for ch in expr:
        if in_quote:
            current += ch
            if ch == quote_char:
                in_quote = False
        elif ch in ("'", '"'):
            in_quote = True
            quote_char = ch
            current += ch
        elif ch == " ":
            if current:
                tokens.append(current)
                current = ""
        else:
            current += ch

    if current:
        tokens.append(current)
    return tokens


def _parse_condition(expr: str) -> ConditionExpr:
    """Parse a condition expression string into a ConditionExpr AST.

    Supports:
    - Literals: true, false
    - Compare: field op value  (op one of ==, !=, >, <, >=, <=)
    - Logical: expr and expr, expr or expr, not expr
    No parenthesized grouping — keeps parser simple.
    """
    expr = expr.strip()

    # --- Literals ---
    if expr.lower() == "true":
        return LiteralExpr(value=True)
    if expr.lower() == "false":
        return LiteralExpr(value=False)

    tokens = _tokenize(expr)

    # --- NOT ---
    if tokens and tokens[0].lower() == "not":
        child = _parse_condition(" ".join(tokens[1:]))
        return LogicalExpr(op="not", children=(child,))

    # --- OR (lowest precedence, split on first 'or') ---
    for i, tok in enumerate(tokens):
        if tok.lower() == "or":
            left = _parse_condition(" ".join(tokens[:i]))
            right = _parse_condition(" ".join(tokens[i + 1 :]))
            return LogicalExpr(op="or", children=(left, right))

    # --- AND (split on first 'and') ---
    for i, tok in enumerate(tokens):
        if tok.lower() == "and":
            left = _parse_condition(" ".join(tokens[:i]))
            right = _parse_condition(" ".join(tokens[i + 1 :]))
            return LogicalExpr(op="and", children=(left, right))

    # --- Compare: field op value ---
    # tokens should be [field, op, value] or [field, op, value_parts...]
    # Handle two-character ops that may be split (shouldn't happen with good yaml)
    if len(tokens) >= 3:
        # Try to find operator token
        for op in (">=", "<=", "!=", "==", ">", "<"):
            if len(tokens) >= 2 and tokens[1] == op:
                field_name = tokens[0]
                value_raw = " ".join(tokens[2:])
                parsed_val = _parse_value(value_raw)
                return CompareExpr(field=field_name, op=op, value=parsed_val)

    raise ValueError(f"Cannot parse condition: {expr!r}")


# ---------------------------------------------------------------------------
# PolicyRule / PolicySet
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PolicyRule:
    """Single policy rule with matching pattern and action."""

    name: str
    capability_pattern: str
    condition: str  # raw string form
    condition_ast: ConditionExpr  # parsed AST
    action: str
    priority: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PolicySet:
    """Immutable collection of policy rules, sorted by priority descending."""

    rules: tuple[PolicyRule, ...] = ()


# ---------------------------------------------------------------------------
# PolicyParser
# ---------------------------------------------------------------------------

_VALID_ACTIONS = {"allow", "deny", "require_review", "degrade"}


class PolicyParser:
    """Parses YAML-based policy definitions into PolicySet objects."""

    def parse(self, yaml_content: str) -> PolicySet:
        """Parse YAML string into a PolicySet.

        Validates structure, parses condition expressions, and returns
        an immutable PolicySet sorted by priority (highest first).
        """
        try:
            data: Any = yaml.safe_load(yaml_content)
        except yaml.YAMLError as exc:
            raise ValueError(f"Invalid YAML: {exc}") from exc

        if data is None:
            # Empty document → empty policy set
            return PolicySet(rules=())

        if not isinstance(data, dict):
            raise ValueError(f"Expected mapping at top level, got {type(data).__name__}")

        raw_policies = data.get("policies", [])
        if raw_policies is None:
            raw_policies = []

        if not isinstance(raw_policies, list):
            raise ValueError("'policies' must be a list")

        rules: list[PolicyRule] = []
        for i, entry in enumerate(raw_policies):
            rule = self._parse_rule(entry, index=i)
            rules.append(rule)

        # Sort by priority descending so highest-priority rules are evaluated first
        sorted_rules = tuple(sorted(rules, key=lambda r: r.priority, reverse=True))
        logger.debug("Parsed %d policy rules", len(sorted_rules))
        return PolicySet(rules=sorted_rules)

    def parse_file(self, path: Path) -> PolicySet:
        """Load and parse a YAML policy file from disk."""
        content = path.read_text(encoding="utf-8")
        return self.parse(content)

    def _parse_rule(self, entry: Any, *, index: int) -> PolicyRule:
        """Validate and convert a raw dict entry into a PolicyRule."""
        if not isinstance(entry, dict):
            raise ValueError(
                f"Policy entry [{index}] must be a mapping, got {type(entry).__name__}"
            )

        name = entry.get("name")
        if not name or not isinstance(name, str):
            raise ValueError(f"Policy entry [{index}] missing or invalid 'name'")

        capability = entry.get("capability")
        if not capability or not isinstance(capability, str):
            raise ValueError(f"Policy '{name}' missing or invalid 'capability'")

        condition_str = entry.get("condition")
        if condition_str is None or not isinstance(condition_str, str):
            raise ValueError(f"Policy '{name}' missing or invalid 'condition'")

        action = entry.get("action")
        if not action or not isinstance(action, str):
            raise ValueError(f"Policy '{name}' missing or invalid 'action'")
        if action not in _VALID_ACTIONS:
            raise ValueError(
                f"Policy '{name}' has unknown action '{action}'; valid: {_VALID_ACTIONS}"
            )

        priority = entry.get("priority", 0)
        if not isinstance(priority, int):
            raise ValueError(f"Policy '{name}' priority must be an integer")

        metadata: dict[str, Any] = {
            k: v
            for k, v in entry.items()
            if k not in ("name", "capability", "condition", "action", "priority")
        }

        try:
            ast = _parse_condition(condition_str)
        except ValueError as exc:
            raise ValueError(f"Policy '{name}' condition parse error: {exc}") from exc

        return PolicyRule(
            name=name,
            capability_pattern=capability,
            condition=condition_str,
            condition_ast=ast,
            action=action,
            priority=priority,
            metadata=metadata,
        )
