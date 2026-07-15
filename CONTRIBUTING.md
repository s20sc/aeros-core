# Contributing to AEROS

## Dev Setup

```bash
git clone <repo>
cd aeros-core
pip install -e ".[dev]"

# Run tests
pytest tests/ -v

# Lint
ruff check src/

# Type check
mypy src/
```

## Adding a new ECM

1. Create `ecm_library/<your_ecm>/ecm.yaml` and `permissions.yaml`
2. Add skills in `skills/*.py`
3. Register in `ECMRegistry`

## Adding a Robot Adapter

Implement `RobotABC` from `aeros.interfaces` and register in `config/settings.py`.

## Pull Request Checklist

- [ ] Tests pass: `pytest tests/`
- [ ] Lint clean: `ruff check src/`
- [ ] Type check: `mypy src/`
- [ ] Coverage ≥ 60%: `pytest --cov --cov-fail-under=60`
- [ ] New ECMs validated with `ECMValidator`
