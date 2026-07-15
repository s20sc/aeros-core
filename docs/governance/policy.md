# Policy Engine API

The Policy Engine evaluates declarative YAML rules against runtime context to permit or deny agent actions before they execute.

## Policy DSL Format

```yaml
# policies/robot_safety.yaml
version: "1.0"
policies:
  - id: max_velocity
    description: Limit end-effector speed in shared workspace
    priority: 100
    conditions:
      - field: velocity
        op: gt
        value: 0.5
    effect: deny
    reason: "Velocity exceeds safe limit for shared workspace"

  - id: workspace_boundary
    description: Prevent movement outside operational envelope
    priority: 90
    conditions:
      - field: target.z
        op: lt
        value: 0.0
    effect: deny
    reason: "Target position is below floor level"

  - id: require_grasp_confirmation
    description: Require object detection before grasp
    priority: 80
    conditions:
      - field: action
        op: eq
        value: grasp
      - field: object_detected
        op: eq
        value: false
    effect: deny
    reason: "Cannot grasp without confirmed object detection"
```

## Condition Expression Syntax

Each condition has three fields:

| Field | Description | Example |
|-------|-------------|---------|
| `field` | Dot-path into context dict | `target.z`, `velocity` |
| `op` | Comparison operator | `eq`, `ne`, `gt`, `gte`, `lt`, `lte`, `in`, `not_in` |
| `value` | Expected value | `0.5`, `"grasp"`, `["idle", "ready"]` |

Multiple conditions in one policy use AND logic. Use separate policies for OR logic.

## PolicyParser

Loads and validates policy YAML files.

```python
from aeros.governance.policy import PolicyParser

parser = PolicyParser()

# Load from file
policies = parser.load_file("policies/robot_safety.yaml")

# Load from string
yaml_str = """
version: "1.0"
policies:
  - id: test_policy
    conditions:
      - field: speed
        op: gt
        value: 1.0
    effect: deny
    reason: "Too fast"
"""
policies = parser.load_str(yaml_str)
print(f"Loaded {len(policies)} policies")
```

## PolicyEvaluator

Evaluates a context dict against a list of policies. Returns on the first matching deny; allows if no policy matches.

```python
from aeros.governance.policy import PolicyParser, PolicyEvaluator

parser = PolicyParser()
policies = parser.load_file("policies/robot_safety.yaml")
evaluator = PolicyEvaluator(policies)

context = {
    "agent_id": "arm_agent",
    "action": "move",
    "velocity": 0.8,
    "target": {"x": 0.3, "y": 0.1, "z": 0.5},
}

result = evaluator.evaluate(context)

if result.allowed:
    print("Action permitted")
else:
    print(f"Denied by policy '{result.policy_id}': {result.reason}")
```

`EvaluationResult` fields:

| Field | Type | Description |
|-------|------|-------------|
| `allowed` | `bool` | True if action is permitted |
| `policy_id` | `str \| None` | ID of the matching policy, or None |
| `reason` | `str \| None` | Human-readable denial reason |

## PolicyAnalyzer

Static analysis tool that detects conflicts and redundancies across a policy set.

```python
from aeros.governance.policy import PolicyParser, PolicyAnalyzer

parser = PolicyParser()
policies = parser.load_file("policies/robot_safety.yaml")

analyzer = PolicyAnalyzer(policies)
report = analyzer.analyze()

for conflict in report.conflicts:
    print(f"Conflict: {conflict.policy_a} vs {conflict.policy_b}: {conflict.description}")

for shadow in report.shadows:
    print(f"Shadow: {shadow.shadowed} is unreachable due to {shadow.shadower}")
```

## Conflict Resolution Rules

When multiple policies match the same context:

1. **Deny takes precedence over allow** — a single deny blocks the action.
2. **Higher priority evaluated first** — `priority` field (integer, higher = first).
3. **First match wins within same priority** — policies are evaluated in declaration order.

## Policy Examples

### 1. Speed limit

```yaml
- id: speed_limit
  conditions:
    - field: velocity
      op: gt
      value: 0.5
  effect: deny
  reason: "Velocity exceeds 0.5 m/s"
```

### 2. Zone restriction

```yaml
- id: restricted_zone
  conditions:
    - field: target.x
      op: gt
      value: 2.0
  effect: deny
  reason: "Target is in restricted zone (x > 2.0)"
```

### 3. Action allowlist

```yaml
- id: allowed_actions
  conditions:
    - field: action
      op: not_in
      value: ["move", "grasp", "release", "idle"]
  effect: deny
  reason: "Action is not in the permitted allowlist"
```

### 4. Emergency stop propagation

```yaml
- id: estop_active
  priority: 1000
  conditions:
    - field: estop
      op: eq
      value: true
  effect: deny
  reason: "Emergency stop is active"
```

### 5. Joint angle limit

```yaml
- id: joint_angle_limit
  conditions:
    - field: joint_6_angle
      op: gt
      value: 170
  effect: deny
  reason: "Joint 6 angle exceeds 170 degrees"
```

### 6. Payload limit

```yaml
- id: payload_limit
  conditions:
    - field: payload_kg
      op: gt
      value: 5.0
  effect: deny
  reason: "Payload exceeds 5 kg rated capacity"
```

### 7. Require calibration

```yaml
- id: require_calibration
  conditions:
    - field: calibrated
      op: eq
      value: false
    - field: action
      op: ne
      value: calibrate
  effect: deny
  reason: "Robot must be calibrated before operation"
```

### 8. Time-of-day restriction

```yaml
- id: maintenance_window
  conditions:
    - field: hour_utc
      op: gte
      value: 2
    - field: hour_utc
      op: lt
      value: 4
  effect: deny
  reason: "Operations suspended during maintenance window (02:00-04:00 UTC)"
```

### 9. Human proximity

```yaml
- id: human_proximity
  conditions:
    - field: human_distance_m
      op: lt
      value: 0.5
  effect: deny
  reason: "Human is within 0.5 m safety radius"
```

### 10. Force limit

```yaml
- id: force_limit
  conditions:
    - field: contact_force_n
      op: gt
      value: 30
  effect: deny
  reason: "Contact force exceeds 30 N threshold"
```
