# Contract Engine API

The Contract Engine validates compatibility between agents and capabilities using a six-dimension model, ensuring that version mismatches, missing features, and incompatible interfaces are caught before deployment.

## Six-Dimension Contract Model

| Dimension | Key | Description |
|-----------|-----|-------------|
| Interface | `interface` | Message types and field schemas exchanged |
| Behavior | `behavior` | Temporal ordering and sequencing constraints |
| Quality | `quality` | Latency, throughput, and reliability requirements |
| Resource | `resource` | CPU, memory, and bandwidth budgets |
| Security | `security` | Authentication scheme and permission scope |
| Lifecycle | `lifecycle` | Version compatibility and deprecation rules |

## Contract YAML Format

```yaml
# contracts/arm_agent_v1.yaml
contract_id: arm_agent_v1
agent: arm_agent
version: "1.2.0"

interface:
  inputs:
    - name: move_command
      type: MoveCommand
      fields:
        - {name: target, type: Position, required: true}
        - {name: velocity, type: float, required: false, default: 0.1}
  outputs:
    - name: move_result
      type: MoveResult

behavior:
  sequence: [idle, moving, idle]
  max_duration_s: 30.0

quality:
  max_latency_ms: 100
  min_success_rate: 0.99

resource:
  max_cpu_percent: 40
  max_memory_mb: 512

security:
  auth: token
  permissions: [move, grasp, release]

lifecycle:
  min_compatible_version: "1.0.0"
  deprecated_after: "2.0.0"
```

## ContractParser

Loads contract YAML files and returns validated `Contract` objects.

```python
from aeros.governance.contracts import ContractParser

parser = ContractParser()

# Load from file
contract = parser.load_file("contracts/arm_agent_v1.yaml")
print(contract.contract_id)   # arm_agent_v1
print(contract.version)       # 1.2.0

# Load from dict
data = {
    "contract_id": "minimal",
    "agent": "test_agent",
    "version": "0.1.0",
}
contract = parser.load_dict(data)
```

## CompatibilityChecker

Runs four categories of checks between a provider contract and a consumer contract.

```python
from aeros.governance.contracts import ContractParser, CompatibilityChecker

parser = ContractParser()
provider = parser.load_file("contracts/arm_agent_v1.yaml")
consumer = parser.load_file("contracts/planner_consumer.yaml")

checker = CompatibilityChecker()
report = checker.check(provider, consumer)

if report.compatible:
    print("Contracts are compatible")
else:
    for issue in report.issues:
        print(f"[{issue.dimension}] {issue.severity}: {issue.message}")
```

### Four Check Categories

| Category | What It Checks |
|----------|---------------|
| **Interface** | Required fields present, types match, no missing outputs |
| **Quality** | Consumer latency requirement >= provider guarantee |
| **Resource** | Consumer budget does not exceed provider allocation |
| **Lifecycle** | Provider version satisfies consumer's `min_compatible_version` |

`CompatibilityReport` fields:

| Field | Type | Description |
|-------|------|-------------|
| `compatible` | `bool` | True if all checks pass |
| `issues` | `list[Issue]` | List of detected incompatibilities |

`Issue` fields: `dimension`, `severity` (`error`/`warning`), `message`.

## SemverEngine

Evaluates semantic version constraints.

```python
from aeros.governance.contracts import SemverEngine

semver = SemverEngine()

# Check if version satisfies a minimum
ok = semver.satisfies("1.2.0", min_version="1.0.0")  # True
ok = semver.satisfies("0.9.0", min_version="1.0.0")  # False

# Check deprecation
deprecated = semver.is_deprecated("1.2.0", deprecated_after="2.0.0")  # False
deprecated = semver.is_deprecated("2.1.0", deprecated_after="2.0.0")  # True

# Parse and compare
v = semver.parse("1.2.3")
print(v.major, v.minor, v.patch)  # 1 2 3
```

## Example Contract

A minimal contract for a gripper agent:

```yaml
contract_id: gripper_agent_v1
agent: gripper_agent
version: "1.0.0"

interface:
  inputs:
    - name: grasp_command
      type: GraspCommand
      fields:
        - {name: object_id, type: str, required: true}
        - {name: force_n, type: float, required: false, default: 10.0}
  outputs:
    - name: grasp_result
      type: GraspResult

quality:
  max_latency_ms: 200
  min_success_rate: 0.95

resource:
  max_cpu_percent: 10
  max_memory_mb: 128

lifecycle:
  min_compatible_version: "1.0.0"
```
