# Contributing

## Development Setup

```bash
cd ollama-fusion-gateway
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
pre-commit install
```

## Workflow

1. Make your changes.
2. Run `make check` to ensure lint, format, types, and 100% coverage pass.
3. Add or update tests for any new behavior.
4. Update `CHANGELOG.md` if applicable.
5. Open a pull request.

## Quality Gates

All pull requests must pass:

- `ruff check ollama_fusion_gateway tests`
- `ruff format --check ollama_fusion_gateway tests`
- `mypy ollama_fusion_gateway tests --strict`
- `pytest --cov=ollama_fusion_gateway --cov-report=term-missing --cov-fail-under=100`

## Code Style

- Target Python 3.11+.
- Use type hints; run `mypy --strict`.
- Keep functions small and focused.
- Add docstrings to public modules, classes, and functions.
- Prefer `pathlib` over raw string paths.
