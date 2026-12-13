# Changelog

All notable changes to FrameSafe will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-13

### Added

- Core serialization functions `serialize()`, `to_json_compatible()`, and `dumps()` enforcing strict JSON (`allow_nan=False`).
- `pd.DataFrame` conversion to `list[dict]` records, plus `pd.Series`, `pd.Index`, and `pd.Categorical` support without mutating input objects.
- NumPy scalar (`int8`–`uint64`, `float16`–`float64`, `np.bool_`, `np.str_`, `np.datetime64`, `np.timedelta64`) and N-dimensional `np.ndarray` conversion preserving 64-bit integer and double precision.
- Missing value (`NaN`, `NaT`, `pd.NA`) and infinity (`+inf`, `-inf`) handling via `SerializationPolicy` (`inf_mode`, `nan_mode`, `datetime_mode`, and `max_depth`).
- ISO 8601 and `epoch_ms` datetime serialization, including non-nanosecond timestamps and pre-1970 / post-2262 dates.
- Descriptive exception hierarchy: `FrameSafeError`, `UnsupportedTypeError`, `NonFiniteValueError`, `MissingValueError`, `KeyCollisionError`, and `MaxDepthExceededError`.
- Optional FastAPI `FrameSafeResponse` integration (`framesafe[fastapi]`).
- Reproducible benchmark script (`benchmarks/benchmark_serialization.py`), documentation, examples, pytest test suite, Ruff configuration, and GitHub Actions CI/CD workflows.
