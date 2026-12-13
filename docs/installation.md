# Installation Guide

## Requirements

- Python 3.10 or newer
- `numpy >= 1.24`
- `pandas >= 2.0`
- Optional: `fastapi >= 0.100` (for `framesafe.integrations.fastapi`: `install`, `FrameSafeMiddleware`, and `FrameSafeResponse`)
- Optional: `pyarrow` or `fastparquet` (for `framesafe check *.parquet` and Arrow-backed Pandas dtypes)

## Standard Installation

Install the core package:

```bash
pip install framesafe
```

## With FastAPI Support

Install the `fastapi` extra to use `framesafe.integrations.fastapi` (`install`, `FrameSafeMiddleware`, and `FrameSafeResponse`, also re-exported as `framesafe.FrameSafeResponse`):

```bash
pip install "framesafe[fastapi]"
```

## Optional Parquet & PyArrow Support

Reading `.parquet` files with `framesafe check` or serializing PyArrow-backed Pandas columns (`dtype_backend="pyarrow"`) requires an optional Parquet/Arrow engine such as `pyarrow` (recommended) or `fastparquet`:

```bash
pip install pyarrow
```

## Installing from Source (Development)

Clone the repository and install in editable mode with development tools:

```bash
git clone https://github.com/jiyanshuj/framesafe.git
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
