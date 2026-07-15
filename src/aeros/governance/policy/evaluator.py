"""PolicyEvaluator: evaluates capabilities against a PolicySet."""

from __future__ import annotations

import fnmatch
import logging
from datetime import UTC, datetime
from typing import Any

from aeros.governance.policy.parser import (
    CompareExpr,
    ConditionExpr,
    LiteralExpr,
    LogicalExpr,
    PolicyRule,
    PolicySet,
)
from aeros.governance.types import EvalContext, PolicyAction, PolicyDecision

logger = logging.getLogger(__name__)

# Priority order for conflict resolution when multiple rules match.
# Lower number = higher priority in resolution (deny wins over allow).
_ACTION_PRECEDENCE: dict[str, int] = {
    "deny": 0,
    "require_review": 1,
    "degrade": 2,
    "allow": 3,
}


def _get_field_value(context: EvalContext, field: str) -> Any:
    """Resolve a (possibly dotted) field path from EvalContext.

    Supports top-level EvalContext attributes and nested dict access
    like 'sensor_status.camera' or fields in 'extra'.
    """
    parts = field.split(".", 1)
    root = parts[0]

    # Direct attribute lookup on EvalContext
    if hasattr(context, root):
        value = getattr(context, root)
        if len(parts) == 2:
            # Nested dict access (e.g. sensor_status.camera)
            if isinstance(value, dict):
                return value.get(parts[1])
            return None
        return value

    # Fallback: check context.extra
    if root in context.extra:
        value = context.extra[root]
        if len(parts) == 2 and isinstance(value, dict):
            return value.get(parts[1])
        return value

    return None


def _coerce_for_compare(context_val: Any, rule_val: Any) -> tuple[Any, Any]:
    """Coerce context and rule values to compatible types for comparison.

    Handles bool, float, and string comparisons.
    """
    # Boolean: context side may be bool, rule side may be bool
    if isinstance(context_val, bool) or isinstance(rule_val, bool):
        return bool(context_val), bool(rule_val)
    # Numeric: try float coercion
    if isinstance(rule_val, float):
        try:
            return float(context_val), rule_val
        except (TypeError, ValueError):
            return context_val, rule_val
    return context_val, rule_val


def _eval_compare(expr: CompareExpr, context: EvalContext) -> bool:
    """Evaluate a comparison expression against the context."""
    ctx_val = _get_field_value(context, expr.field)
    lhs, rhs = _coerce_for_compare(ctx_val, expr.value)

    try:
        if expr.op == "==":
            return bool(lhs == rhs)
        if expr.op == "!=":
            return bool(lhs != rhs)
        if expr.op == ">":
            return bool(lhs > rhs)
        if expr.op == "<":
            return bool(lhs < rhs)
        if expr.op == ">=":
            return bool(lhs >= rhs)
        if expr.op == "<=":
            return bool(lhs <= rhs)
    except TypeError:
        logger.warning("Type error comparing field '%s': %r vs %r", expr.field, lhs, rhs)
        return False

    return False


def _eval_condition(expr: ConditionExpr, context: EvalContext) -> bool:
    """Recursively evaluate a condition expression against the context."""
    if isinstance(expr, LiteralExpr):
        return expr.value
    if isinstance(expr, CompareExpr):
        return _eval_compare(expr, context)
    if isinstance(expr, LogicalExpr):
        if expr.op == "not":
            return not _eval_condition(expr.children[0], context)
        if expr.op == "and":
            return all(_eval_condition(c, context) for c in expr.children)
        if expr.op == "or":
            return any(_eval_condition(c, context) for c in expr.children)
    return False


def _capability_matches(pattern: str, capability: str) -> bool:
    """Check if a capability matches a glob pattern using fnmatch."""
    return fnmatch.fnmatch(capability, pattern)


def _resolve_action(matched_rules: list[PolicyRule]) -> PolicyRule:
    """Select the winning rule from a set of matched rules.

    Resolution strategy:
    1. Among rules with the highest priority value, pick by action precedence
       (deny > require_review > degrade > allow).
    2. If still tied, take the first one in the sorted list (already sorted by priority).
    """
    # Sort by (priority desc, action precedence asc)
    return sorted(
        matched_rules,
        key=lambda r: (-r.priority, _ACTION_PRECEDENCE.get(r.action, 99)),
    )[0]


class PolicyEvaluator:
    """Evaluates capability requests against a compiled PolicySet."""

    def __init__(self, policy_set: PolicySet) -> None:
        """Initialize with a compiled policy set."""
        self._policy_set = policy_set
        logger.debug("PolicyEvaluator ready with %d rules", len(policy_set.rules))

    async def evaluate(self, capability: str, context: EvalContext) -> PolicyDecision:
        """Evaluate a capability request and return a policy decision.

        Steps:
        1. Filter rules whose capability_pattern matches the capability.
        2. Filter rules whose condition evaluates to True given the context.
        3. Among matching rules, resolve conflicts by priority then action precedence.
        4. Default to ALLOW if no rule matches.
        """
        matched: list[PolicyRule] = []
        for rule in self._policy_set.rules:
            if not _capability_matches(rule.capability_pattern, capability):
                continue
            if _eval_condition(rule.condition_ast, context):
                matched.append(rule)
                logger.debug("Rule '%s' matched capability '%s'", rule.name, capability)

        timestamp = datetime.now(tz=UTC).isoformat()

        if not matched:
            logger.debug("No rules matched '%s'; defaulting to ALLOW", capability)
            return PolicyDecision(
                action=PolicyAction.ALLOW,
                rule_name="<default>",
                capability=capability,
                reason="No matching rule; default allow",
                timestamp=timestamp,
            )

        winner = _resolve_action(matched)
        action = PolicyAction(winner.action)
        logger.info(
            "Policy decision for '%s': %s (rule='%s', priority=%d)",
            capability,
            action.value,
            winner.name,
            winner.priority,
        )
        return PolicyDecision(
            action=action,
            rule_name=winner.name,
            capability=capability,
            reason=winner.condition,
            timestamp=timestamp,
        )
