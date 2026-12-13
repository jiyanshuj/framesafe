# FrameSafe

Standard `json.dumps()`, FastAPI's `jsonable_encoder`, and `pandas.DataFrame.to_json()` crash on Pandas/NumPy payloads or silently corrupt `float32` decimals, `NaN`/`Infinity`, 64-bit integers, and custom DataFrame indexes.

```python
import json, numpy as np, pandas as pd
from framesafe import dumps, inspect

df = pd.DataFrame({
    "tx_id": [1, 9_007_199_254_740_996],
    "score": pd.Series([0.1, np.nan], dtype="float32"),
    "ratio": [0.5, np.inf],
})
payload = {"rows": df, "weights": np.array([0.1, 0.2], dtype=np.float32)}

# Before: TypeError: Object of type DataFrame is not JSON serializable
json.dumps(payload, allow_nan=False)

# After: '{"rows": [{"tx_id": 1, "score": 0.1, "ratio": 0.5}, {"tx_id": 9007199254740996, "score": null, "ratio": null}], "weights": [0.1, 0.2]}'
dumps(payload)
```

Diagnose issues and silent data loss upfront with FrameSafe Doctor:

```python
df = pd.DataFrame({
    "tx_id": [1, 9_007_199_254_740_996],
    "score": pd.Series([0.1, np.nan], dtype="float32"),
    "meta": ["ok", 1 + 2j],
})
inspect(df).print()
```

```text
FrameSafe Doctor — Diagnostic Report
======================================
[WARNING] FS003 — Integer precision risk
  Column: tx_id
  Integer exceeds JavaScript safe range [-(2**53-1), 2**53-1] and may lose precision in browser clients.
  Suggestion: Cast 64-bit IDs to strings or set js_safe_integers='stringify' for browser consumers.
[WARNING] FS002 — Missing values
  Column: score
  Missing values (NaN/NaT/pd.NA) detected and converted to null.
  Suggestion: Fill or drop missing values before serialization, or keep nan_mode='null'.
[ERROR] FS001 — Unsupported type
  Column: meta
  Unsupported type 'complex' cannot be serialized to JSON.
  Suggestion: Convert the unsupported object to a standard Python, NumPy, or Pandas type.
Summary: 1 errors, 2 warnings, 0 info | serializable=False
```

## Features

- **Vectorized DataFrame & NumPy conversion:** Converts DataFrames, `MultiIndex` columns (`join` or `nest`), non-default single/`MultiIndex` row indexes (`include` default, `drop`, or `error`), Series, Indexes, and N-dimensional NumPy arrays without mutating inputs.
- **ML-safe float & integer handling:** Shortest round-trip decimal conversion for `float32`/`float16` (`float32_mode="shortest"`), strict extended-precision float guards, and configurable JavaScript 64-bit integer safety (`js_safe_integers`).
- **Missing, infinity & temporal policies:** Converts `NaN`/`NaT`/`pd.NA` (`"null"` or `"error"`), `+inf`/`-inf` (`"null"`, `"error"`, or `"string"`), and timestamps/timedeltas (`"iso"` or `"epoch_ms"`).
- **Real API payload types & custom hooks:** Built-in support for `UUID`, `Decimal`, `Enum`, `set`/`frozenset`, `dataclass`, `Path`, `bytes`/`bytearray`, and Pydantic v2 `BaseModel`, plus `SerializationPolicy(type_handlers=...)` / `register_type()`.
- **FrameSafe Doctor & production tooling:** `inspect()`, `serialize_with_report()`, `report.to_json()`, `report.to_markdown()`, CLI `framesafe check payload.json|.csv|.parquet`, and pytest `framesafe.testing.assert_json_safe()` with privacy-safe defaults (`include_values=False`).
- **Zero-friction FastAPI integration:** `install(app)` preserves `response_model` validation and filtering; optional `FrameSafeMiddleware` counts and logs route conversions without raw payload values.

> **JavaScript Interoperability Note:** FrameSafe preserves full 64-bit integer precision in RFC 8259 JSON (including integers outside $\pm(2^{53} - 1)$). However, standard JavaScript `JSON.parse()` decodes all JSON numbers into IEEE-754 float64 values and silently rounds integers beyond `Number.MAX_SAFE_INTEGER` (`9007199254740991`). If your API consumers are browser clients handling 64-bit IDs, cast those columns to strings before serializing.

## Installation

```bash
pip install framesafe
```

With optional FastAPI support:

```bash
pip install "framesafe[fastapi]"
```

See [docs/installation.md](docs/installation.md) for development setup and Python version support.

## Quickstart

```python
import pandas as pd
from framesafe import dumps, serialize

df = pd.DataFrame(
    {
        "name": ["Alex", "John"],
        "score": [95.5, float("nan")],
    }
)

# JSON-compatible Python records:
# [{"name": "Alex", "score": 95.5}, {"name": "John", "score": None}]
result = serialize(df)

# Strict RFC 8259 JSON string (always uses allow_nan=False):
# '[{"name": "Alex", "score": 95.5}, {"name": "John", "score": null}]'
json_str = dumps(df)
```

With nested NumPy data and a custom `SerializationPolicy`:

```python
import numpy as np
import pandas as pd
from framesafe import SerializationPolicy, dumps

policy = SerializationPolicy(inf_mode="error", nan_mode="null", datetime_mode="iso")
payload = {
    "model_version": "1.2.0",
    "weights": np.array([0.4, 0.6], dtype=np.float64),
    "predictions": pd.DataFrame(
        {
            "id": pd.Series([1, pd.NA], dtype="Int64"),
            "created_at": [pd.Timestamp("2026-01-01T12:00:00Z"), pd.NaT],
        }
    ),
}

json_str = dumps(payload, policy=policy)
```

## FastAPI Usage

Call `framesafe.integrations.fastapi.install(app)` so endpoints can return raw DataFrames, NumPy arrays, or nested dicts directly without wrapping every return value:

```python
import numpy as np
import pandas as pd
from fastapi import FastAPI
from framesafe import SerializationPolicy
from framesafe.integrations.fastapi import FrameSafeResponse, install

app = FastAPI()
install(app, policy=SerializationPolicy(inf_mode="null"))


@app.get("/predictions")
def predictions():
    df = pd.DataFrame({"id": [1, 2], "score": [0.91, np.nan]})
    return {"predictions": df, "weights": np.array([0.1, 0.2], dtype=np.float32)}


# Or return FrameSafeResponse directly on an individual route:
@app.get("/manual")
def manual_predictions() -> FrameSafeResponse:
    df = pd.DataFrame({"id": [1, 2], "score": [0.91, np.nan]})
    return FrameSafeResponse({"predictions": df})
```

### Important FastAPI Caveats

1. **Zero-friction setup (`install(app, policy=...)`) preserves FastAPI semantics:**
   `install(app)` configures route conversion only for that `FastAPI` / `APIRouter` instance (with no global monkey-patching and without mutating shared child routers), preserves `response_model` validation, response filtering, dependencies, headers, status codes, and custom `APIRoute` classes, and preserves native FastAPI `include_router()` behavior (in FastAPI `0.100.x`, child router routes are snapshotted when `include_router()` is called; register routes on child routers before calling `include_router()` for cross-version compatibility).
2. **Returning `FrameSafeResponse(...)` directly skips `response_model`:**
   When a path operation returns a `Response` instance directly (`FrameSafeResponse(...)`), FastAPI treats it as a pre-built response and skips `response_model` validation and response filtering.
3. **Why `default_response_class=FrameSafeResponse` alone is not enough:**
   Setting `FastAPI(default_response_class=FrameSafeResponse)` (or `@app.get(..., response_class=FrameSafeResponse)`) still sends raw return values through FastAPI's `serialize_response` / `jsonable_encoder` *before* `FrameSafeResponse.render()` runs. Depending on your FastAPI version, a raw `DataFrame` either raises `ValueError` / `PydanticSerializationError` (e.g. FastAPI 0.100–0.162) or returns a `200` column-oriented dict rather than FrameSafe's strict record list (FastAPI 0.168+). Use `install(app)` (or return `FrameSafeResponse(...)` / `serialize(...)`) instead.

## Why Not `orjson` / `pandas.to_json()` / `Pydantic`?

FrameSafe complements these tools rather than replacing them:

| Concern | `orjson` | `pandas.DataFrame.to_json()` | `Pydantic v2` | **FrameSafe** |
| --- | --- | --- | --- | --- |
| **Nested `dict` + `DataFrame` + `ndarray`** | No (`DataFrame` fails) | Single `DataFrame`/`Series` only | Requires custom validators | Yes (native, unmutated) |
| **`float32` shortest decimal (`0.1`)** | Yes | Truncates (`double_precision=10` default) | Widens unless custom | Yes (`float32_mode="shortest"`) |
| **Strict `inf_mode="error"` & `nan_mode="error"`** | No (maps `inf`/`NaN` to `null`) | Always `null` | Custom validator needed | Built-in policy + Doctor |
| **Multi-error Doctor & loss counts** | No (raises on first error) | No | Validation errors only | `inspect()` + `serialize_with_report()` |
| **Index & `MultiIndex` safety** | N/A | Drops index silently | N/A | `include` / `drop` / `error` + `join`/`nest` |
| **100k × 4 homo / 100k × 5 realistic** | `75.82 ms` / `137.39 ms` *(over `serialize`)* | `50.35 ms` / `366.93 ms` | Validation-bound | `serialize`: `55.19 ms` / `114.53 ms`<br>`dumps`: `175.63 ms` / `277.93 ms` |

**When to use FrameSafe:** FastAPI / ML / analytics endpoints combining metadata dicts with DataFrames and NumPy arrays, pipelines enforcing browser/strict JSON policies, and CI checks validating payload safety with `inspect()` or `assert_json_safe()`.

**When NOT to use FrameSafe:**
- **Pure disk/batch table exports with Pandas orientations (`split`, `table`, `columns`):** `DataFrame.to_json()` writes specialized table schemas directly to strings or files cleanly.
- **Pure Rust-speed JSON encoding of already-clean Python/NumPy dicts:** Calling `orjson.dumps()` directly (or `orjson.dumps(framesafe.serialize(payload))`) is faster than `json.dumps` when you do not need FrameSafe's strict policy enforcement.
- **Out-of-core multi-gigabyte tables:** FrameSafe materializes converted Python objects and JSON strings in memory rather than streaming JSONL chunks yet.

## FrameSafe Doctor & Loss Reports

Use `inspect()` to diagnose multiple serialization issues in a single pass, `serialize_with_report()` to capture conversion counts alongside serialized output, or export reports directly for CI logs and PR comments:

```python
from framesafe import inspect, serialize_with_report

report = inspect(payload)
report.print()
json_report = report.to_json()
markdown_summary = report.to_markdown()

if report.is_serializable:
    result = serialize_with_report(payload)
    print(result.data)
    print(result.report.transformations.to_dict())
```

### CLI Check (`framesafe check`)

Validate `.json`, `.csv`, or `.parquet` payloads from a terminal or CI step (exits with code `1` when errors are found):

```bash
framesafe check payload.json
framesafe check predictions.csv --format json --policy "inf_mode=error,js_safe_integers=error"
```

### Pytest Helper (`assert_json_safe`)

```python
from framesafe import SerializationPolicy
from framesafe.testing import assert_json_safe

def test_api_payload_is_strictly_json_safe(sample_df):
    assert_json_safe(sample_df, policy=SerializationPolicy(inf_mode="error"))
```

### FastAPI Route Conversion Metrics

Count and log conversions per route without logging raw payload values:

```python
from framesafe.integrations.fastapi import FrameSafeMiddleware, install

install(
    app,
    enable_metrics=True,
    metrics_callback=lambda event: print(event.to_dict()),
)
# Or add FrameSafeMiddleware manually with app.add_middleware(FrameSafeMiddleware, callback=...)
```

Reports and middleware metrics exclude raw data values by default (`include_values=False`) to avoid leaking sensitive payloads into logs.

## Benchmarks

Measured with [benchmarks/benchmark_serialization.py](benchmarks/benchmark_serialization.py) (Python 3.10.0, `numpy 2.2.6`, `pandas 2.3.3`, `orjson 3.13.0`; minimum wall-clock time across 3 runs at 10k/100k and 1 run at 1M):

| Workload | `framesafe.inspect` | `framesafe.serialize` | `framesafe.dumps` | `orjson(serialize)` | `pandas.to_json` |
| --- | ---: | ---: | ---: | ---: | ---: |
| **10k × 4 homogeneous** | 0.31 ms | 3.43 ms | 16.37 ms | 5.22 ms | 4.99 ms |
| **10k × 5 realistic (NA/NaN/inf/tz)** | 0.70 ms | 9.16 ms | 22.91 ms | 9.33 ms | 29.96 ms |
| **100k × 4 homogeneous** | 1.19 ms | 55.19 ms | 175.63 ms | 75.82 ms | 50.35 ms |
| **100k × 5 realistic (NA/NaN/inf/tz)** | 2.33 ms | 114.53 ms | 277.93 ms | 137.39 ms | 366.93 ms |
| **1M × 4 homogeneous** | 16.57 ms | 632.16 ms | 2,124.00 ms | 797.04 ms | 594.87 ms |
| **1M × 5 realistic (NA/NaN/inf/tz)** | 30.47 ms | 1,156.85 ms | 2,754.38 ms | 1,490.51 ms | 4,555.60 ms |

*(Compared against FrameSafe v0.2.0 on 100k rows: `serialize` improved from `495.78 ms` → `55.19 ms` homogeneous and `939.63 ms` → `114.53 ms` realistic; `inspect` improved from `471.55 ms` → `1.19 ms` homogeneous and `998.64 ms` → `2.33 ms` realistic.)*

## Documentation & Examples

- [Installation Guide](docs/installation.md)
- [API Reference](docs/api-reference.md)
- [Future Architecture Proposal](docs/architecture-proposal.md)
- [Benchmarks](benchmarks/benchmark_serialization.py)
- [Usage Examples](examples/)
- [Contributing](CONTRIBUTING.md)
- [Security Policy](SECURITY.md)

## License

MIT License — see [LICENSE](LICENSE).
