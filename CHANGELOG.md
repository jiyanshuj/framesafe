# Changelog

All notable changes to FrameSafe will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.1] - 2026-12-13

### Fixed

- Restricted `dumps()` `indent` and `separators` whitespace to RFC 8259 ASCII whitespace (`" \t\r\n"`), rejecting Unicode whitespace (such as `\u00a0` or `\u2003`), control characters (`\v`, `\f`), and non-`bool` encoder flags (`allow_nan`, `ensure_ascii`, `sort_keys`).
- Rejected `SerializationPolicy(max_depth=None)` cleanly with `ValueError`.
- Routed Pydantic v2 `BaseModel` serialization through Python field inspection / `model_dump(mode="python")` rather than `model_dump(mode="json")`, ensuring `nan_mode`, `inf_mode`, `decimal_mode`, `bytes_mode`, `datetime_mode`, `js_safe_integers`, and custom `type_handlers` cannot be silently bypassed by nested models or Pydantic serializers.
- Made global custom type registration (`register_type()`, `unregister_type()`, `clear_registered_types()`) thread-safe with `threading.RLock` and isolated per-traversal via immutable handler snapshots; preserved cycle/depth checks and error handling across custom handlers.
- Enforced `max_depth` and `max_objects` before `response_model` validation on typed FastAPI routes registered via `framesafe.integrations.fastapi.install()`, and enforced `max_output_bytes` on serialized JSON responses after validation and filtering.
- Fixed `framesafe.testing.assert_json_safe(strict_warnings=True)` when warning buckets are truncated beyond `max_issues`, and distinguished retained vs. total detected issue counts on `DiagnosticReport` (`has_warnings`, `retained_issue_count`, `total_error_count`, `total_warning_count`, `total_info_count`, `total_detected_issues`, `total_affected_count`).
- Detected duplicate JSON object keys at parse time in `framesafe check` (`FS004`, exit code `1`), added `--strict-json` to reject `NaN`/`Infinity`/`-Infinity` constants when strict parsing is desired, and rejected invalid `--max-issues < 1` inputs cleanly.
- Fixed vectorized `MultiIndex` column nesting paths (`multiindex_mode="nest"`) in `src/framesafe/_vectorized.py` so vectorized diagnostic paths match reference traversal identically.

### Documentation & CI

- Updated repository URLs across metadata and docs to `https://github.com/jiyanshuj/framesafe`, fixed FastAPI import paths in `docs/installation.md`, updated `SECURITY.md` supported versions (`0.3.x`), and updated `docs/api-reference.md` and `docs/architecture-proposal.md`.
- Made all `README.md` code examples runnable, refined comparison claims for `orjson` / `pandas.to_json()` / `Pydantic v2`, and documented strict JSON vs. lossless serialization, browser-safe integer options (`js_safe_integers`), `response_model` schema trade-offs, resource limits (`max_depth`, `max_objects`, `max_output_bytes`), in-memory processing limits, non-redacted truncated `repr()` previews (`include_values=True`), and optional Parquet/PyArrow dependencies.
- Expanded Hypothesis and dtype/index regression coverage, tested `.parquet` CLI checks under PyArrow, and added `cross-platform-smoke` (`windows-latest`, `macos-latest`) in `.github/workflows/ci.yml`.

## [0.3.0] - 2026-12-13

### Added

- Pandas `MultiIndex` column support via `multiindex_mode` (`"join"` default with configurable `multiindex_sep="_"`, or `"nest"` for nested dictionaries) with collision checks across both joined keys and nested paths.
- Explicit `index` policy (`"include"` default, `"drop"`, or `"error"`) supporting single and `MultiIndex` row indexes (`NonDefaultIndexError` when `"error"`).
- Production Doctor tooling:
  - CLI command `framesafe check <path>` supporting `.json`, `.csv`, and `.parquet` files with `--format text|json`, `--policy` overrides, and exit code `1` when serialization errors exist (`framesafe.cli` / `[project.scripts]`).
  - Pytest helper `framesafe.testing.assert_json_safe(obj, policy=None)` failing with formatted Doctor diagnostics and resolution suggestions.
  - Optional `FrameSafeMiddleware` and `RouteConversionMetric` in `framesafe.integrations.fastapi` (also configurable via `install(..., enable_metrics=True, metrics_callback=...)`) counting conversions per route and logging privacy-safe summaries with zero raw values by default.
  - `DiagnosticReport.to_json()` and `DiagnosticReport.to_markdown()` for structured CI outputs and Markdown summaries.
- `framesafe.integrations.fastapi.install(app, policy=None)` for zero-friction FastAPI/APIRouter integration without global monkey-patching, letting endpoints return raw DataFrames, NumPy arrays, or nested dicts directly while preserving `response_model` validation and field filtering (`include`, `exclude`, `exclude_none`, `exclude_unset`, `by_alias`).
- Vectorized DataFrame column conversion and diagnostics in `src/framesafe/_vectorized.py` (homogeneous `int`, `float`, `bool`, `datetime64`, `timedelta64`, `string`, `category`, and string `object` columns), achieving 7.7x–9.0x faster `serialize()` and >300x faster `inspect()` at 100k rows compared to v0.2.0 while matching slow-path output and diagnostics identically.
- `float32_mode` policy option (`"shortest"` default, or `"widen"`) converting `np.float32`/`np.float16` scalars, arrays, and DataFrame/Series columns using shortest round-trip decimal representation, plus Doctor code `FS011` flagging widened `float32`/`float16` values when `float32_mode="widen"`.
- Built-in support for `UUID`, `Decimal` (`decimal_mode="str"` default or `"float"`), `Enum`, `set`/`frozenset`, `dataclass`, `pathlib.Path`, `bytes`/`bytearray`/`np.bytes_` (`bytes_mode="base64"` default or `"error"`), and Pydantic v2 `BaseModel` (when already imported, no hard dependency).
- Custom type hook via `SerializationPolicy(type_handlers=...)` and `register_type()` / `unregister_type()` / `clear_registered_types()`, with all handler outputs routed through FrameSafe's safety policies.
- `DiagnosticReport.converted_types` and Doctor code `FS012` reporting converted types in addition to failures.

### Changed

- Non-default DataFrame row indexes (single `Index` and `MultiIndex`) are now preserved by default (`index="include"`, omitting unnamed 0-based `RangeIndex(0, n, 1)`), preventing silent index data loss; pass `index="drop"` for the v0.2.0 omission behavior or `index="error"` to reject non-default indexes.
- Doctor issue `FS007` ("Dropped index labels") is raised from `"info"` to `"warning"` whenever meaningful (non-default) index labels are dropped (`index="drop"` or non-default `Series` index).
- `bytes`, `np.bytes_`, `set`, `frozenset`, `UUID`, `Decimal`, `Enum`, `dataclass`, `Path`, and Pydantic `BaseModel` now serialize by default instead of raising `UnsupportedTypeError` (use `bytes_mode="error"` to reject binary payloads).
- `np.float32` and `np.float16` now default to `float32_mode="shortest"` (e.g., `np.float32(0.1)` serializes as `0.1` instead of `0.10000000149011612`); pass `float32_mode="widen"` for the previous behavior.
- `SerializationPolicy.max_objects` now defaults to `None` (unbounded) so large DataFrames (such as 250k+ or 1M rows) serialize without failing; pass `max_objects=...` as an opt-in safety limit for untrusted inputs.

## [0.2.0] - 2026-12-13

### Added

- **FrameSafe Doctor diagnostics:** `inspect()` and `serialize_with_report()` backed by a shared traversal and policy engine so diagnostics and serialization cannot disagree.
- Structured `DiagnosticIssue`, `DiagnosticReport`, `TransformationSummary`, and `SerializationResult` types with stable codes (`FS001`–`FS010`), per-column aggregation, actionable suggestions, `max_issues` truncation, and privacy-safe defaults (`include_values=False`).
- Configurable `SerializationPolicy` controls: `js_safe_integers` (`"allow"`, `"error"`, `"stringify"`), `max_objects` (`1_000_000`), and `max_output_bytes`.
- New exception classes: `UnsafeIntegerError`, `ExtendedPrecisionFloatError`, `MaxObjectsExceededError`, and `MaxOutputSizeExceededError`.
- Hypothesis property-based tests, runtime PyArrow CI compatibility tests, minimum-dependency CI job, and [docs/architecture-proposal.md](docs/architecture-proposal.md).

### Changed (Behavioral & Compatibility Notes)

- `dumps()` now validates formatting arguments (`indent`, `sort_keys`, `ensure_ascii`, `separators`, `allow_nan=False`) and rejects `cls`, `default`, `skipkeys`, `check_circular`, `allow_nan=True`, and invalid `separators`/`indent` values with `ValueError` instead of forwarding arbitrary kwargs.
- `SerializationPolicy` now enforces a default `max_objects=1_000_000` limit (`max_objects=None` restores unbounded object traversal).
- `datetime_mode="epoch_ms"` now uses consistent integer floor millisecond rounding for Python `datetime.datetime` matching `pd.Timestamp` (previously `datetime` used `round()`).

### Fixed

- Rejected Python-equivalent DataFrame column and dict keys (such as `[1, True]`, `[0, False]`, `[1.0, True]`) in `KeyCollisionError` checks instead of silently overwriting values.
- Tracked `id()` circular references for `object`-dtype NumPy arrays and fixed 0-D `ndarray` recursion depth accounting (`depth + 1`) to prevent `RecursionError` on self-referencing 0-D arrays.
- Hardened `dumps()` by blocking `cls`, `default`, `skipkeys`, `check_circular`, `allow_nan=True`, and invalid `separators`/`indent` values that could bypass strict JSON output.
- Unified `epoch_ms` millisecond floor rounding between Python `datetime.datetime` and `pd.Timestamp`.
- Added precision-loss and float64-overflow guards for extended-precision NumPy floats (`np.longdouble` with >52 mantissa bits).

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
