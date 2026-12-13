# Installation Guide

## Requirements

- Python 3.10 or newer
- `numpy >= 1.24`
- `pandas >= 2.0`
- Optional: `fastapi >= 0.100` (for `FrameSafeResponse`)

## Standard Installation

Install the core package:

```bash
pip install framesafe
```

## With FastAPI Support

Install the `fastapi` extra to use `framesafe.fastapi.FrameSafeResponse`:

```bash
pip install "framesafe[fastapi]"
```

## Installing from Source (Development)

Clone the repository and install in editable mode with development tools:

```bash
git clone https://github.com/jiyanshujain/framesafe.git
cd framesafe
python -m venv .venv
# Linux / macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install --upgrade pip setuptools wheel
pip install -e ".[dev]"
```

Verify the installation by running the test suite and linter:

```bash
pytest
ruff check src tests examples
ruff format --check src tests examples
```
