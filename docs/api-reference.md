# API Reference

## Core Functions (`framesafe`)

### `serialize(data, *, policy=None, inf_mode=None, nan_mode=None, datetime_mode=None, js_safe_integers=None, float32_mode=None, decimal_mode=None, bytes_mode=None, index=None, multiindex_mode=None, multiindex_sep=None, max_depth=None, max_objects=None)`

*(Alias: `to_json_compatible`)*

Convert Pandas, NumPy, and nested Python objects into a new structure composed strictly of JSON-compatible Python built-ins (`dict`, `list`, `str`, `int`, `float`, `bool`, `None`). Passing `None` for any keyword override uses the value from `policy` (or `DEFAULT_POLICY`).

### `dumps(data, *, policy=None, inf_mode=None, nan_mode=None, datetime_mode=None, js_safe_integers=None, float32_mode=None, decimal_mode=None, bytes_mode=None, index=None, multiindex_mode=None, multiindex_sep=None, max_depth=None, max_objects=None, max_output_bytes=None, **json_kwargs)`

Convert `data` using the shared policy engine and encode to a strict RFC 8259 JSON string with `allow_nan=False`. Only safe formatting keyword arguments (`indent`, `sort_keys`, `ensure_ascii`, `separators`, `allow_nan=False`) are accepted; `cls`, `default`, `skipkeys`, `check_circular`, `allow_nan=True`, non-boolean flags, non-RFC-8259 whitespace in `indent`/`separators` (only ASCII `" \t\r\n"` is permitted), and invalid `separators`/`indent` values raise `ValueError`.

### `inspect(data, *, policy=None, inf_mode=None, nan_mode=None, datetime_mode=None, js_safe_integers=None, float32_mode=None, decimal_mode=None, bytes_mode=None, index=None, multiindex_mode=None, multiindex_sep=None, max_depth=None, max_objects=None, max_issues=100, include_values=False) -> DiagnosticReport`

Inspect `data` using the shared traversal and policy engine without raising on the first error. Aggregates repeated issues per DataFrame column or container path, collects dtype and transformation counts, and excludes raw values unless `include_values=True`.

### `serialize_with_report(data, *, policy=None, inf_mode=None, nan_mode=None, datetime_mode=None, js_safe_integers=None, float32_mode=None, decimal_mode=None, bytes_mode=None, index=None, multiindex_mode=None, multiindex_sep=None, max_depth=None, max_objects=None, max_issues=100, include_values=False) -> SerializationResult`

Perform conversion and diagnostics in a single shared pass, returning `SerializationResult(data=..., report=...)`. Raises policy-configured errors identically to `serialize()`.

---

## Configuration & Diagnostics Models

### `SerializationPolicy`

- `inf_mode`: `"null"` (default), `"error"`, or `"string"`.
- `nan_mode`: `"null"` (default) or `"error"`.
- `datetime_mode`: `"iso"` (default) or `"epoch_ms"` (`datetime.time` and timedelta types always use ISO 8601).
- `js_safe_integers`: `"allow"` (default), `"error"`, or `"stringify"` for integers outside `[-9007199254740991, 9007199254740991]`.
- `float32_mode`: `"shortest"` (default) for shortest round-trip decimal representation or `"widen"` for direct `float64` widening.
- `decimal_mode`: `"str"` (default) or `"float"` for `decimal.Decimal` values.
- `bytes_mode`: `"base64"` (default) or `"error"` for `bytes`, `bytearray`, and `np.bytes_`.
- `index`: `"include"` (default, preserves meaningful/non-default single and `MultiIndex` row indexes in records while omitting unnamed default `0..n-1` `RangeIndex`), `"drop"` (omits index labels and records a Doctor warning), or `"error"` (raises `NonDefaultIndexError`).
- `multiindex_mode`: `"join"` (default, joins column levels with `multiindex_sep`) or `"nest"` (builds nested dicts).
- `multiindex_sep`: Separator string used when `multiindex_mode="join"` (default `"_"`).
- `type_handlers`: Optional mapping of custom types to converter functions (looked up via MRO specificity; outputs still pass through all safety checks).
- `register_type(cls, fn, *, policy=None)`: Register a custom converter globally (thread-safe via lock; each traversal captures an immutable snapshot at start) or return an updated `SerializationPolicy`.

### Unsupported Types & Deterministic Ordering Notes

- **Unsupported types (`UnsupportedTypeError` / `FS001`):** `complex` and `np.complexfloating` values, functions/modules/generators, unmapped custom classes without a `type_handlers` entry, non-string-convertible dict/plain-Index keys (such as raw tuples on a non-`MultiIndex` Index), and extended-precision NumPy floats (`float80`/`float96`/`float128`/`longdouble`) that lose precision or overflow IEEE-754 `float64` (`ExtendedPrecisionFloatError` / `FS010`).
- **Handler recursion & exceptions:** Circular self-returning handlers fail with cycle detection (`FS008`); handlers allocating fresh objects recursively stop at `max_depth` (`MaxDepthExceededError` / `FS009`). Handler exceptions propagate from `serialize()`/`dumps()`/`serialize_with_report()` and are recorded as `FS001` errors in `inspect()` without exposing raw exception text.
- **Deterministic ordering limitations:** `set` and `frozenset` values are serialized with `sorted(value)` when elements are mutually comparable (e.g., homogeneous strings or integers), and fall back to Python's iteration order (`list(value)`) when mixed types raise `TypeError` (for example `{1, "a"}`, where iteration order depends on Python hash randomization).
- `max_depth`: Required positive integer `>= 1` setting the maximum container nesting depth (`128` by default; `None`, `bool`, and `< 1` raise `ValueError`).
- `max_objects`: Optional opt-in cap on visited objects/cells (`None` by default, unbounded; set e.g. `max_objects=1_000_000` as a guard for untrusted inputs).
- `max_output_bytes`: Optional UTF-8 byte cap enforced by `dumps()` and `install(app)` HTTP responses (default `None`). Note: FrameSafe materializes converted structures and JSON strings in memory.

### `DiagnosticIssue`, `DiagnosticReport`, `TransformationSummary`, `SerializationResult`

`DiagnosticReport` exposes `.issues`, `.errors`, `.warnings`, `.infos`, `.is_serializable`, `.has_warnings`, `.retained_issue_count`, `.total_error_count`, `.total_warning_count`, `.total_info_count`, `.total_detected_issues`, `.total_affected_count`, `.dtypes`, `.converted_types`, `.transformations`, `.truncated`, `.format()`, `.print()`, `.to_dict()`, `.to_json()`, and `.to_markdown()`.

- When `max_issues` truncates retained buckets (`truncated=True`), `.is_serializable`, `.has_warnings`, and `.total_*` still track all detected issues rather than only retained buckets.
- Reports omit raw payload cell/element values by default (`include_values=False`). Structural JSON paths and DataFrame column names are retained in diagnostic metadata; enabling `include_values=True` stores truncated `repr()` previews (up to 64 characters) and is **not** redacted.

### Testing & CLI (`framesafe.testing`, `framesafe.cli`)

- `framesafe.testing.assert_json_safe(obj, policy=None, *, strict_warnings=False, max_issues=100, include_values=False) -> DiagnosticReport`: Pytest assertion helper raising `AssertionError` with formatted FrameSafe Doctor findings when errors (or any warnings, even if truncated past `max_issues`, when `strict_warnings=True`) or `max_output_bytes` limits fail.
- `framesafe check <path> [--format text|json] [--policy ...] [--max-issues N] [--include-values] [--strict-json]`: Inspects `.json`, `.csv`, or `.parquet` payloads and exits with code `1` when errors are found (or `2` for invalid flags/unreadable files).
  - Parquet support (`.parquet`) requires an optional engine (`pyarrow` or `fastparquet`).
  - For `.json` inputs, duplicate object keys are detected at parse time (`FS004`, exit `1`), and parsing is permissive for non-RFC constants (`NaN`, `Infinity`, `-Infinity`) by default so Doctor can report `FS002`/`FS005`; pass `--strict-json` to reject non-standard constants at parse time (exit `2`).

| Code | Default Severity | Meaning |
| --- | --- | --- |
| `FS001` | `error` | Unsupported object or key type |
| `FS002` | `warning` / `error` | Missing values (`NaN`, `NaT`, `pd.NA`) |
| `FS003` | `warning` / `error` / `info` | Integer outside JavaScript safe range `±(2**53 - 1)` |
| `FS004` | `error` | Duplicate DataFrame column or colliding dict/JSON key |
| `FS005` | `warning` / `error` | Non-finite floats (`+inf`, `-inf`) |
| `FS006` | `info` | Temporal value converted (`Timestamp`/`datetime`/`timedelta`/`Period`) |
| `FS007` | `warning` / `error` | Meaningful DataFrame or Series index labels omitted (`index='drop'` / `Series` list) or rejected (`index='error'`) |
| `FS008` | `error` | Circular reference detected |
| `FS009` | `error` | Resource limit exceeded (`max_depth` / `max_objects`) |
| `FS010` | `error` | Extended-precision NumPy float precision loss or overflow |
| `FS011` | `warning` | `float32`/`float16` widened to `float64` (`float32_mode="widen"`) |
| `FS012` | `info` | Built-in extended or custom-registered type converted |

---

## FastAPI Integration (`framesafe.integrations.fastapi`)

Requires `pip install "framesafe[fastapi]"`. Also lazily exported as `framesafe.FrameSafeResponse`.

- `install(app, policy=None, *, enable_metrics=False, metrics_callback=None, metrics_logger=None, metrics_counts=None) -> app`: Attaches instance-scoped FrameSafe conversion to a `FastAPI` app or `APIRouter` (and its included routers) without global monkey-patching or mutating shared child routers. Endpoints can return raw DataFrames, Series, NumPy arrays, or mixed dicts directly while preserving `response_model` validation, field filtering (`include`, `exclude`, `exclude_none`, `exclude_unset`, `by_alias`), dependencies, headers, status codes, and custom `APIRoute` subclasses. Native FastAPI `include_router()` semantics are preserved across versions (routes added to a child router *after* `include_router()` are ignored on FastAPI `0.100.x` snapshots and resolved dynamically on modern FastAPI).
- `FrameSafeMiddleware(app, *, callback=None, logger=None, log_level=INFO, counts=None, log_zero_conversions=False)`: Optional ASGI middleware that counts conversions per route template and logs privacy-safe summary metadata (no raw payload values) with an optional `RouteConversionMetric` callback.
- `FrameSafeResponse(content, status_code=200, ..., *, policy=None, inf_mode=None)`: Direct `JSONResponse` subclass. Returning a `FrameSafeResponse` instance directly from a FastAPI route bypasses `response_model` validation and `jsonable_encoder`.
- Passing `default_response_class=FrameSafeResponse` to `FastAPI(...)` does **not** bypass FastAPI's `serialize_response` / `jsonable_encoder` for non-`Response` return values (older FastAPI releases raise `ValueError` / `PydanticSerializationError` on raw DataFrames, while newer FastAPI 0.168+ releases serialize a column-oriented dict rather than FrameSafe's record list); prefer `install(app)`.
- **Schema vs. policy conflicts (`response_model`):** FastAPI runs `response_model` validation and serialization *after* FrameSafe conversion so validation and sensitive-field filtering are never bypassed. As a result, a Pydantic field typed as lax `int` will coerce stringified `js_safe_integers="stringify"` values back into unquoted JSON numbers (losing browser precision protection), and `StrictInt` will raise `ResponseValidationError`; type browser-safe 64-bit IDs as `str | int` or `str` (or use `js_safe_integers="error"` to fail before validation). Similarly, typed `float` fields coerce stringified `"Infinity"` (`inf_mode="string"`) back to floats and fail or normalize on output, while `decimal_mode="str"` strings coerce back to `float` if the schema declares `float`. Note that on `install(app)`, `max_output_bytes` checks the final JSON body size *after* `response_model` filtering.

---

## Exceptions (`framesafe.exceptions`)

- `FrameSafeError(Exception)` — base exception
- `UnsupportedTypeError(FrameSafeError, TypeError)`
- `NonFiniteValueError(FrameSafeError, ValueError)`
- `MissingValueError(FrameSafeError, ValueError)`
- `KeyCollisionError(FrameSafeError, ValueError)`
- `MaxDepthExceededError(FrameSafeError, ValueError)`
- `MaxObjectsExceededError(FrameSafeError, ValueError)`
- `MaxOutputSizeExceededError(FrameSafeError, ValueError)`
- `UnsafeIntegerError(FrameSafeError, ValueError)`
- `ExtendedPrecisionFloatError(FrameSafeError, ValueError)`
- `NonDefaultIndexError(FrameSafeError, ValueError)`

> **JavaScript Precision Note:** RFC 8259 JSON and FrameSafe preserve full 64-bit integers (`int64` / `uint64`), while JavaScript `JSON.parse()` loses precision beyond `Number.MAX_SAFE_INTEGER` (`9007199254740991`). Use `js_safe_integers="stringify"` or cast 64-bit IDs to strings for browser consumers.
