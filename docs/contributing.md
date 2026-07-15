# Contributing

## Development Setup

```bash
git clone https://github.com/s20sc/aeros-core
cd aeros-core
pip install -e ".[dev]"
```

Verify the setup:

```bash
pytest tests/ -v
ruff check src/
mypy src/
```

## Development Workflow

1. Fork the repository on GitHub
2. Create a feature branch: `git checkout -b feature/my-feature`
3. Write tests first, then implement (see Testing section)
4. Verify all checks pass before opening a PR
5. Open a pull request against `main`

## Code Standards

### Formatting and Linting

The project uses `ruff` for linting and formatting:

```bash
# Check for lint issues
ruff check src/

# Auto-fix where possible
ruff check src/ --fix
```

Key rules enforced:
- `E`, `F`, `W` - pycodestyle and pyflakes
- `I` - import sorting (isort-compatible)
- `N` - naming conventions (PEP 8)
- `UP` - pyupgrade (modern Python syntax)
- `B` - bugbear (common pitfalls)
- `C4` - comprehension style

Line length limit: 100 characters.

### Type Checking

The project uses `mypy` in strict mode:

```bash
mypy src/
```

All public functions must have type annotations. `Any` is not allowed without a comment explaining why.

### Code Style

- Functions under 50 lines; files under 800 lines
- Immutable data: return new objects, do not mutate arguments
- Handle errors explicitly - no silent swallowing
- Use constants, not magic numbers or strings

## Testing Requirements

### Minimum coverage: 60%

Run tests with coverage:

```bash
pytest tests/ -v --cov=src/aeros --cov-report=term-missing --cov-fail-under=60
```

### Test organization

Mirror the source tree under `tests/`:

```
tests/
├── core/
│   ├── test_agent.py
│   └── test_planner.py
├── ecm/
│   ├── test_loader.py
│   ├── test_registry.py
│   └── test_sandbox.py
└── runtime/
    ├── test_robot.py
    └── test_world_state.py
```

### Writing tests

```python
# tests/core/test_planner.py
import pytest
from aeros.core.planner import ReactivePlanner

def test_plan_returns_action_list():
    planner = ReactivePlanner()
    actions = planner.plan("make dumplings", observation={}, context={})
    assert isinstance(actions, list)
    assert len(actions) > 0

def test_plan_unknown_goal_returns_empty():
    planner = ReactivePlanner()
    actions = planner.plan("do something impossible", observation={}, context={})
    assert actions == []
```

### Async tests

```python
import pytest

@pytest.mark.asyncio
async def test_agent_run():
    # pytest-asyncio handles the event loop
    result = await agent.run("test goal", max_turns=1)
    assert result["status"] in ("done", "max_turns")
```

## Nox Sessions

Run all checks in isolation:

```bash
nox -s lint        # ruff check
nox -s typecheck   # mypy
nox -s tests       # pytest + coverage
```

## PR Checklist

Before opening a pull request, verify:

- [ ] `pytest tests/ --cov-fail-under=60` passes
- [ ] `ruff check src/` reports no issues
- [ ] `mypy src/` reports no errors
- [ ] New public functions have type annotations and docstrings
- [ ] No hardcoded secrets or magic values
- [ ] No mutation of function arguments

## Commit Message Format

```
<type>: <short description>

<optional body>
```

Types: `feat`, `fix`, `refactor`, `docs`, `test`, `chore`, `perf`

Examples:
```
feat: add timeout support to ROS2Robot.act()
fix: prevent registry from loading duplicate ECM names
docs: update ECM permission field descriptions
test: add integration test for sandbox syscall blocking
```

## Reporting Issues

Open an issue on GitHub with:
- AEROS version (`pip show aeros`)
- Python version (`python --version`)
- Minimal reproduction steps
- Expected vs actual behavior
