# Contributing to FrameSafe

Thank you for considering contributing to FrameSafe!

## Setting Up a Development Environment

1. Fork and clone the repository:
   ```bash
   git clone https://github.com/jiyanshujain/framesafe.git
   cd framesafe
   ```
2. Create a virtual environment and install dev dependencies:
   ```bash
   python -m venv .venv
   # Activate .venv, then:
   pip install --upgrade pip setuptools wheel
   pip install -e ".[dev]"
   ```

## Code Standards

- **Formatting & Linting:** We use Ruff (`ruff check` and `ruff format`) with configuration in `pyproject.toml`.
- **Typing:** All public functions and classes must include accurate Python 3.10+ type annotations.
- **Tests:** Every bug fix or new feature must include pytest tests covering normal behavior, edge cases, and failure modes.
- **Scope:** Keep changes minimal, well-documented, and free of unnecessary dependencies.

## Running Checks

```bash
ruff check src tests examples
ruff format --check src tests examples
pytest -v
```

## Submitting a Pull Request

1. Create a descriptive branch (`git checkout -b fix/handle-edge-case`).
2. Make focused commits with clear messages.
3. Ensure all tests and Ruff checks pass locally.
4. Open a pull request describing the motivation and behavior change.
