# API Reference

## Core Functions (`framesafe`)

### `serialize(data, *, policy=None, inf_mode=None, nan_mode=None, datetime_mode=None, max_depth=None)`

*(Alias: `to_json_compatible`)*

Convert Pandas, NumPy, and nested Python objects into a new structure composed strictly of JSON-compatible Python built-ins (`dict`, `list`, `str`, `int`, `float`, `bool`, `None`).

**Parameters:**

- `data` (`Any`): Input `pd.DataFrame`, `pd.Series`, `pd.Index`, `pd.Categorical`, `np.ndarray`, NumPy scalar, datetime/timedelta, or nested `dict` / `list` / `tuple`.
- `policy` (`SerializationPolicy | None`, keyword-only): Optional base policy object. Defaults to `DEFAULT_POLICY`.
- `inf_mode` (`Literal["null", "error", "string"] | None`, keyword-only): Optional override for `+inf` / `-inf` handling.
- `nan_mode` (`Literal["null", "error"] | None`, keyword-only): Optional override for `NaN`, `NaT`, and `pd.NA` handling.
- `datetime_mode` (`Literal["iso", "epoch_ms"] | None`, keyword-only): Optional override for datetime/timestamp serialization (`datetime.time` and timedelta types always use ISO 8601).
- `max_depth` (`int | None`, keyword-only): Optional override for maximum container nesting depth (default `128`).

**Returns:** `Any` — A new JSON-compatible Python object. Original inputs are never mutated.

**Raises:**
- `ValueError`: If an invalid mode or `max_depth < 1` is provided.
- `NonFiniteValueError`: If `+inf` or `-inf` is encountered with `inf_mode="error"`.
- `MissingValueError`: If `NaN`, `NaT`, or `pd.NA` is encountered with `nan_mode="error"`.
- `KeyCollisionError`: If duplicate DataFrame column names or dictionary keys collide in JSON.
- `MaxDepthExceededError`: If container nesting exceeds `max_depth`.
- `UnsupportedTypeError`: If an unsupported type is encountered as a value or dictionary key.
- `FrameSafeError`: If a circular reference is detected in nested containers.

---

### `dumps(data, *, policy=None, inf_mode=None, nan_mode=None, datetime_mode=None, max_depth=None, **json_kwargs)`

Convert `data` using `serialize` and serialize to a strict RFC 8259 JSON string with `json.dumps(..., allow_nan=False)`.

**Parameters:**

- `data`, `policy`, `inf_mode`, `nan_mode`, `datetime_mode`: Same as `serialize()`.
- `**json_kwargs` (`Any`): Keyword arguments forwarded to `json.dumps` (e.g., `indent`, `sort_keys`, `ensure_ascii`, `separators`). Passing `allow_nan=True` raises `ValueError`.

**Returns:** `str` — Strict JSON string guaranteed not to contain `NaN` or `Infinity` tokens.

---

### `SerializationPolicy(inf_mode="null", nan_mode="null", datetime_mode="iso", max_depth=128)`

Frozen dataclass encapsulating serialization behavior:

- `inf_mode`: `"null"` (default), `"error"`, or `"string"`.
- `nan_mode`: `"null"` (default) or `"error"`.
- `datetime_mode`: `"iso"` (default) or `"epoch_ms"`.
- `max_depth`: Maximum nesting depth before raising `MaxDepthExceededError` (default `128`).

---

## FastAPI Integration (`framesafe.integrations.fastapi`)

Requires the optional `fastapi` dependency (`pip install "framesafe[fastapi]"`). Also lazily exported as `framesafe.FrameSafeResponse`.

### `FrameSafeResponse(content, status_code=200, headers=None, media_type=None, background=None, *, policy=None, inf_mode=None)`

Subclass of `fastapi.responses.JSONResponse` whose `render()` method serializes `content` via `framesafe.dumps(content, policy=self.policy, inf_mode=self.inf_mode, ensure_ascii=False, separators=(",", ":"))`.

> **Important notes:**
> - Returning a `FrameSafeResponse` instance directly from a FastAPI route bypasses `response_model` validation and `jsonable_encoder`.
> - Passing `default_response_class=FrameSafeResponse` to `FastAPI(...)` does **not** bypass `jsonable_encoder` for non-`Response` return values; FastAPI attempts to run `jsonable_encoder` on raw `pd.DataFrame` or `np.ndarray` return values before `render()` is called.

---

## Exceptions (`framesafe.exceptions`)

All exceptions are re-exported from the top-level `framesafe` package.

- **`FrameSafeError(Exception)`**: Base class for all FrameSafe errors.
- **`UnsupportedTypeError(FrameSafeError, TypeError)`**: Raised when an unsupported object type is encountered. Exposes `.value_type` and `.path` (e.g. `"$['rows'][0]['bad']"`).
- **`NonFiniteValueError(FrameSafeError, ValueError)`**: Raised when `+inf` or `-inf` is encountered with `inf_mode="error"`. Exposes `.value` and `.path`.
- **`MissingValueError(FrameSafeError, ValueError)`**: Raised when `NaN`, `NaT`, or `pd.NA` is encountered with `nan_mode="error"`. Exposes `.value` and `.path`.
- **`KeyCollisionError(FrameSafeError, ValueError)`**: Raised when duplicate DataFrame columns or colliding dictionary keys would overwrite data in JSON. Exposes `.json_key` and `.path`.
- **`MaxDepthExceededError(FrameSafeError, ValueError)`**: Raised when container nesting exceeds `max_depth`. Exposes `.max_depth` and `.path`.

> **JavaScript Precision Note:** RFC 8259 JSON and FrameSafe preserve full 64-bit integers (`int64` / `uint64`), while JavaScript `JSON.parse()` converts numbers to IEEE-754 float64 and loses precision beyond `Number.MAX_SAFE_INTEGER` (`2**53 - 1 = 9007199254740991`). Convert 64-bit IDs to strings if browser clients consume them directly.
