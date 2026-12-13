# FrameSafe

**Safe Pandas DataFrame serialization for Python APIs.**

FrameSafe converts Pandas DataFrames, Series, NumPy scalars/arrays, timestamps, and nested Python structures into standard JSON-compatible Python data that passes strict `json.dumps(..., allow_nan=False)` without mutating your inputs.

## Features

- **DataFrames to JSON-compatible records:** Converts `pd.DataFrame` instances into `list[dict]` records across standard and nullable Pandas dtypes (`Int64`, `Float64`, `boolean`, `string`, `category`, `datetime64`, `timedelta64`).
- **NumPy type conversion:** Converts NumPy integers, floats, booleans, strings, `datetime64`, `timedelta64`, and N-dimensional `ndarray`s into native Python types while preserving 64-bit integer and double precision.
- **Missing-value handling:** Converts `NaN`, `NaT`, and `pd.NA` to `None` (`null` in JSON), or raises `MissingValueError` when `nan_mode="error"`.
- **Infinity handling:** Configurable `+inf` / `-inf` policies via `inf_mode="null"` (default), `"error"`, or `"string"`.
- **Datetime serialization:** Serializes `datetime`, `date`, `time`, `pd.Timestamp`, and `np.datetime64` as ISO 8601 strings (or integer Unix milliseconds with `datetime_mode="epoch_ms"`), and `timedelta` / `pd.Timedelta` / `np.timedelta64` as ISO 8601 durations.
- **FrameSafe Doctor diagnostics:** Inspect payloads with `inspect()` to surface multiple serialization errors, aggregated missing-value reports, JavaScript unsafe integer risks, dropped index labels, and resolution suggestions without failing on the first error (`include_values=False` by default for privacy).
- **Loss & transformation reports:** Use `serialize_with_report()` to obtain converted JSON-safe data alongside exact counts of `NaN`/`NaT`/`pd.NA`/`inf` conversions, timestamps, dropped indices, and unsafe JS integers.
- **Configurable policies & nested support:** Share `SerializationPolicy` instances across `serialize()`, `dumps()`, `inspect()`, `serialize_with_report()`, and `FrameSafeResponse`; enforce `max_depth`, `max_objects`, `max_output_bytes`, and `js_safe_integers`; reject Python/JSON key collisions (`1` vs `True`, `1` vs `"1"`, duplicate columns) with `KeyCollisionError`; and handle nested `dict`, `list`, and `tuple` payloads without mutating original inputs.
- **Optional FastAPI integration:** Provides `FrameSafeResponse` when installed with `framesafe[fastapi]`.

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

```python
import numpy as np
import pandas as pd
from fastapi import FastAPI
from framesafe.integrations.fastapi import FrameSafeResponse

app = FastAPI()


@app.get("/predictions")
def predictions() -> FrameSafeResponse:
    df = pd.DataFrame({"id": [1, 2], "score": [0.91, np.nan]})
    return FrameSafeResponse({"predictions": df})
```

### Important FastAPI Caveats

1. **Returning a `Response` instance bypasses `response_model` validation:**
   When a path operation returns `FrameSafeResponse(...)` directly, FastAPI treats it as a pre-built `Response` and skips `response_model` validation, response filtering, and Pydantic serialization. If you need `response_model` validation, convert your payload with `serialize(...)` and return the resulting Python dict/list instead.
2. **Limitations of `default_response_class=FrameSafeResponse`:**
   Setting `FastAPI(default_response_class=FrameSafeResponse)` (or `@app.get(..., response_class=FrameSafeResponse)`) does **not** bypass FastAPI's `jsonable_encoder` when an endpoint returns raw objects. FastAPI runs `jsonable_encoder(result)` *before* passing the output to `FrameSafeResponse.render()`, and `jsonable_encoder` raises `ValueError` on `pd.DataFrame` and `np.ndarray` instances. Return `FrameSafeResponse(...)` directly—or call `serialize(...)` first—when returning Pandas or NumPy objects.

## FrameSafe vs. Pandas `DataFrame.to_json()`

| Aspect | `DataFrame.to_json()` | FrameSafe (`serialize` / `dumps`) |
| --- | --- | --- |
| **Input scope** | Single `DataFrame` or `Series` | Arbitrary nested `dict`/`list`/`tuple` containing `DataFrame`, `Series`, `ndarray`, NumPy scalars, and Python objects |
| **Default timestamps** | Epoch milliseconds unless `date_format="iso"` is passed | ISO 8601 strings by default (configurable via `datetime_mode`) |
| **Float precision** | Truncates to `double_precision=10` by default | Preserves full Python `float` (IEEE-754 double) precision and full 64-bit `int` precision |
| **Infinity handling** | Always converts `inf`/`-inf` to `null` | Configurable: `"null"`, `"error"` (`NonFiniteValueError`), or `"string"` |
| **Return type** | JSON string only (requires `json.loads` to compose into API dicts) | `serialize()` returns Python objects directly; `dumps()` returns strict JSON |
| **Unsupported types** | Falls back to `str` or `default_handler` | Raises descriptive `UnsupportedTypeError` with exact object path |

**When to use FrameSafe:** API responses (FastAPI/Starlette), ML inference payloads combining metadata + NumPy arrays + DataFrames, strict JSON pipelines where `NaN`/`Infinity` tokens must never leak, or workflows where you need Python dicts/lists without re-parsing a JSON string.

**When to use `DataFrame.to_json()`:** Exporting a standalone DataFrame with Pandas-specific orientations (`split`, `table`, `index`, `columns`) directly to disk or a string.

## FrameSafe Doctor & Loss Reports

Use `inspect()` to diagnose multiple serialization issues in a single pass, or `serialize_with_report()` to capture conversion counts alongside serialized output:

```python
from framesafe import inspect, serialize_with_report

report = inspect(payload)
report.print()

if report.is_serializable:
    result = serialize_with_report(payload)
    print(result.data)
    print(result.report.transformations.to_dict())
```

Reports exclude raw data values by default (`include_values=False`) to avoid leaking sensitive payloads into logs.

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
