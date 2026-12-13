"""Shared traversal, conversion, and diagnostic engine for FrameSafe."""

from __future__ import annotations

import base64
import dataclasses
import datetime
import decimal
import enum
import math
import pathlib
import sys
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ._vectorized import (
    _FALLBACK_TO_SLOW,
    _unsafe_int_mask,
    convert_series_vectorized,
)
from .config import JS_MAX_SAFE_INTEGER, SerializationPolicy, get_registered_types
from .diagnostics.report import DiagnosticCollector, Severity
from .exceptions import (
    ExtendedPrecisionFloatError,
    FrameSafeError,
    KeyCollisionError,
    MaxDepthExceededError,
    MaxObjectsExceededError,
    MissingValueError,
    NonDefaultIndexError,
    NonFiniteValueError,
    UnsafeIntegerError,
    UnsupportedTypeError,
)

_NAT_TYPE = type(pd.NaT)
_UNSUPPORTED = object()
_DIAG_SKIP = object()
_TRIE_LEAF = object()
_EPOCH_UTC = datetime.datetime(1970, 1, 1, tzinfo=datetime.timezone.utc)


class _AbortInspection(Exception):
    """Internal control-flow signal when inspection hits a global resource cap."""


@dataclass(slots=True)
class _TraversalState:
    policy: SerializationPolicy
    seen: set[int]
    collector: DiagnosticCollector | None = None
    raise_on_error: bool = True
    build_output: bool = True
    object_count: int = 0
    force_slow_path: bool = False
    global_handlers: Mapping[type[Any], Callable[[Any], Any]] = field(
        default_factory=get_registered_types
    )

    def tick(self, path: str, count: int = 1) -> None:
        self.object_count += count
        if self.collector is not None:
            self.collector.objects_visited = self.object_count
        limit = self.policy.max_objects
        if limit is not None and self.object_count > limit:
            if self.collector is not None:
                self.collector.add_issue(
                    code="FS009",
                    severity="error",
                    title="Object limit exceeded",
                    message=f"Traversal exceeded max_objects ({limit}).",
                    path=path,
                    suggestion=(
                        "Reduce payload size, stream in batches, or raise "
                        "SerializationPolicy(max_objects=...)."
                    ),
                    group_key="max_objects",
                )
            if self.raise_on_error:
                raise MaxObjectsExceededError(limit, path)
            raise _AbortInspection()


def _is_default_range_index(index: pd.Index) -> bool:
    return (
        isinstance(index, pd.RangeIndex)
        and index.start == 0
        and index.step == 1
        and index.name is None
    )


def _is_extended_precision_dtype(dtype: Any) -> bool:
    return int(np.finfo(dtype).nmant) > 52


def _timestamp_to_epoch_ms(ts: pd.Timestamp) -> int:
    # Convert via ms-precision datetime64 to avoid ns overflow outside 1677-2262.
    return int(ts.as_unit("ms").asm8.view("i8"))


def _datetime_to_epoch_ms(dt: datetime.datetime) -> int:
    # Floor integer arithmetic matches pd.Timestamp.as_unit("ms") without float drift.
    dt_utc = (
        dt.astimezone(datetime.timezone.utc)
        if dt.tzinfo is not None
        else dt.replace(tzinfo=datetime.timezone.utc)
    )
    delta = dt_utc - _EPOCH_UTC
    return (delta.days * 86_400 + delta.seconds) * 1_000 + (delta.microseconds // 1_000)


def _format_timestamp(ts: pd.Timestamp, policy: SerializationPolicy) -> str | int:
    if policy.datetime_mode == "epoch_ms":
        return _timestamp_to_epoch_ms(ts)
    return ts.isoformat()


def _format_datetime_like(
    value: pd.Timestamp | datetime.datetime | datetime.date | datetime.time,
    policy: SerializationPolicy,
) -> str | int:
    if policy.datetime_mode == "epoch_ms":
        if isinstance(value, pd.Timestamp):
            return _timestamp_to_epoch_ms(value)
        if isinstance(value, datetime.datetime):
            return _datetime_to_epoch_ms(value)
        if isinstance(value, datetime.date):
            dt = datetime.datetime(
                value.year, value.month, value.day, tzinfo=datetime.timezone.utc
            )
            return _datetime_to_epoch_ms(dt)
    return value.isoformat()


def _json_key_repr(key: str | int | float | bool | None) -> str:
    """Return the string representation json.dumps produces for a dict key."""
    if key is None:
        return "null"
    if isinstance(key, bool):
        return "true" if key else "false"
    if isinstance(key, int):
        return str(key)
    if isinstance(key, float):
        return repr(key)
    return key


def _record_missing(
    value: object,
    state: _TraversalState,
    path: str,
    *,
    column: str | None = None,
    row: int | None = None,
    dtype: str | None = None,
) -> None:
    collector = state.collector
    if collector is not None:
        is_nat = value is pd.NaT or isinstance(
            value, (_NAT_TYPE, np.datetime64, np.timedelta64)
        )
        is_pd_na = value is pd.NA
        severity: Severity = "error" if state.policy.nan_mode == "error" else "warning"
        if severity == "warning":
            if is_nat:
                collector.nat_to_null += 1
            elif is_pd_na:
                collector.na_to_null += 1
            else:
                collector.nan_to_null += 1
        collector.add_issue(
            code="FS002",
            severity=severity,
            title="Missing values",
            message=(
                "Missing values (NaN/NaT/pd.NA) detected"
                + (
                    " and converted to null."
                    if severity == "warning"
                    else " with nan_mode='error'."
                )
            ),
            path=path,
            suggestion=(
                "Fill or drop missing values before serialization, "
                "or keep nan_mode='null'."
            ),
            column=column,
            row=row,
            dtype=dtype,
            raw_value=value,
            has_raw_value=True,
            group_key=column if column is not None else _container_group(path),
        )
    if state.policy.nan_mode == "error" and state.raise_on_error:
        raise MissingValueError(value, path)


def _container_group(path: str) -> str:
    # Group array element diagnostics under the parent array path.
    if "[" in path:
        return path.split("[", 1)[0] or "$"
    return path


def _record_infinity(
    value: float,
    state: _TraversalState,
    path: str,
    *,
    column: str | None = None,
    row: int | None = None,
    dtype: str | None = None,
) -> str | None:
    collector = state.collector
    mode = state.policy.inf_mode
    if collector is not None:
        severity: Severity = "error" if mode == "error" else "warning"
        if mode == "null":
            collector.inf_to_null += 1
            detail = "Non-finite floats (+/-inf) converted to null."
        elif mode == "string":
            collector.inf_to_string += 1
            detail = "Non-finite floats (+/-inf) converted to string literals."
        else:
            detail = "Non-finite floats (+/-inf) rejected by inf_mode='error'."
        collector.add_issue(
            code="FS005",
            severity=severity,
            title="Non-finite floats",
            message=detail,
            path=path,
            suggestion=(
                "Replace +/-inf values at the source or configure inf_mode='null'."
            ),
            column=column,
            row=row,
            dtype=dtype,
            raw_value=value,
            has_raw_value=True,
            group_key=column if column is not None else _container_group(path),
        )
    if mode == "null":
        return None
    if mode == "string":
        return "-Infinity" if value < 0 else "Infinity"
    if state.raise_on_error:
        raise NonFiniteValueError(value, path)
    return None


def _convert_int_with_state(
    value: int,
    state: _TraversalState,
    path: str,
    *,
    column: str | None = None,
    row: int | None = None,
    dtype: str | None = None,
) -> int | str:
    if abs(value) > JS_MAX_SAFE_INTEGER:
        mode = state.policy.js_safe_integers
        collector = state.collector
        if collector is not None:
            if mode == "error":
                severity: Severity = "error"
                collector.integers_unsafe_for_js += 1
                msg = (
                    "Integer exceeds JavaScript Number.MAX_SAFE_INTEGER "
                    "with js_safe_integers='error'."
                )
            elif mode == "stringify":
                severity = "info"
                collector.integers_stringified_for_js += 1
                msg = "Integer outside JavaScript safe range converted to string."
            else:
                severity = "warning"
                collector.integers_unsafe_for_js += 1
                msg = (
                    "Integer exceeds JavaScript safe range [-(2**53-1), 2**53-1] "
                    "and may lose precision in browser clients."
                )
            collector.add_issue(
                code="FS003",
                severity=severity,
                title="Integer precision risk",
                message=msg,
                path=path,
                suggestion=(
                    "Cast 64-bit IDs to strings or set js_safe_integers='stringify' "
                    "for browser consumers."
                ),
                column=column,
                row=row,
                dtype=dtype,
                raw_value=value,
                has_raw_value=True,
                group_key=column if column is not None else _container_group(path),
            )
        if mode == "error":
            if state.raise_on_error:
                raise UnsafeIntegerError(path)
            return value
        if mode == "stringify":
            return str(value)
    return value


def _record_temporal(
    kind: str,
    state: _TraversalState,
    path: str,
    *,
    column: str | None = None,
    row: int | None = None,
    dtype: str | None = None,
) -> None:
    collector = state.collector
    if collector is None:
        return
    if kind == "timestamp":
        collector.timestamps_converted += 1
        msg = (
            "Datetime/Timestamp values formatted using "
            f"datetime_mode={state.policy.datetime_mode!r}."
        )
    elif kind == "timedelta":
        collector.timedeltas_converted += 1
        msg = "Timedelta values serialized as ISO 8601 duration strings."
    else:
        collector.periods_converted += 1
        msg = "Pandas Period values serialized as strings."
    collector.add_issue(
        code="FS006",
        severity="info",
        title="Temporal conversion",
        message=msg,
        path=path,
        suggestion="Ensure API consumers expect this temporal format.",
        column=column,
        row=row,
        dtype=dtype,
        group_key=column if column is not None else _container_group(path),
    )


def _find_custom_handler(
    value: Any,
    policy: SerializationPolicy,
    global_handlers: Mapping[type[Any], Callable[[Any], Any]],
) -> Callable[[Any], Any] | None:
    """Look up a policy-local or snapshot global handler via MRO specificity."""
    val_mro = type(value).__mro__
    if policy.type_handlers:
        for cls in val_mro:
            handler = policy.type_handlers.get(cls)
            if handler is not None:
                return handler
    if global_handlers:
        for cls in val_mro:
            handler = global_handlers.get(cls)
            if handler is not None:
                return handler
    return None


def _record_handler_error(
    state: _TraversalState,
    value: Any,
    exc: Exception,
    path: str,
    *,
    column: str | None = None,
    row: int | None = None,
    dtype: str | None = None,
) -> None:
    if state.collector is None:
        return
    state.collector.add_issue(
        code="FS001",
        severity="error",
        title="Custom handler failed",
        message=(
            f"Converter for '{type(value).__name__}' raised '{type(exc).__name__}'."
        ),
        path=path,
        suggestion=(
            "Fix the registered type handler or Pydantic serializer before serializing."
        ),
        column=column,
        row=row,
        dtype=dtype or type(value).__name__,
        raw_value=value,
        has_raw_value=True,
        group_key=column if column is not None else path,
    )


def _record_converted_type(
    state: _TraversalState,
    type_name: str,
    path: str,
    *,
    column: str | None = None,
    row: int | None = None,
    dtype: str | None = None,
    emit_issue: bool = True,
) -> None:
    collector = state.collector
    if collector is None:
        return
    collector.record_converted_type(type_name)
    if emit_issue:
        collector.add_issue(
            code="FS012",
            severity="info",
            title="Converted extended type",
            message=f"Converted '{type_name}' to JSON-compatible output.",
            path=path,
            suggestion="Verify API consumers expect this converted representation.",
            column=column,
            row=row,
            dtype=dtype or type_name,
            group_key=f"converted:{column or _container_group(path)}:{type_name}",
        )


def _convert_decimal(
    value: decimal.Decimal,
    state: _TraversalState,
    path: str,
    *,
    column: str | None = None,
    row: int | None = None,
    dtype: str | None = None,
) -> str | float | None:
    if value.is_nan():
        _record_missing(value, state, path, column=column, row=row, dtype=dtype)
        return None
    if value.is_infinite():
        inf_val = float("-inf") if value.is_signed() else float("inf")
        return _record_infinity(
            inf_val, state, path, column=column, row=row, dtype=dtype
        )
    _record_converted_type(state, "Decimal", path, column=column, row=row, dtype=dtype)
    if state.policy.decimal_mode == "float":
        py_float = float(value)
        if math.isinf(py_float):
            return _record_infinity(
                py_float, state, path, column=column, row=row, dtype=dtype
            )
        return py_float
    return str(value)


def _convert_scalar_with_state(
    value: Any,
    state: _TraversalState,
    path: str,
    *,
    column: str | None = None,
    row: int | None = None,
    dtype: str | None = None,
) -> Any:
    policy = state.policy
    if value is None:
        return None

    # Handle Enum before int/str because IntEnum/StrEnum subclass primitives.
    if isinstance(value, enum.Enum):
        if _find_custom_handler(value, policy, state.global_handlers) is not None:
            return _UNSUPPORTED
        _record_converted_type(
            state, type(value).__name__, path, column=column, row=row, dtype=dtype
        )
        return _convert_scalar_with_state(
            value.value, state, path, column=column, row=row, dtype=dtype
        )

    if isinstance(value, (uuid.UUID, pathlib.PurePath)):
        if _find_custom_handler(value, policy, state.global_handlers) is not None:
            return _UNSUPPORTED
        type_name = "UUID" if isinstance(value, uuid.UUID) else "Path"
        _record_converted_type(
            state, type_name, path, column=column, row=row, dtype=dtype
        )
        return str(value)

    if isinstance(value, decimal.Decimal):
        if _find_custom_handler(value, policy, state.global_handlers) is not None:
            return _UNSUPPORTED
        return _convert_decimal(value, state, path, column=column, row=row, dtype=dtype)

    if isinstance(value, (bytes, bytearray, np.bytes_)):
        if _find_custom_handler(value, policy, state.global_handlers) is not None:
            return _UNSUPPORTED
        if policy.bytes_mode == "error":
            return _UNSUPPORTED
        _record_converted_type(
            state, type(value).__name__, path, column=column, row=row, dtype=dtype
        )
        return base64.b64encode(bytes(value)).decode("ascii")

    if value is pd.NA or value is pd.NaT or isinstance(value, _NAT_TYPE):
        _record_missing(value, state, path, column=column, row=row, dtype=dtype)
        return None

    # Check datetime64/timedelta64 before np.integer
    # (timedelta64 subclasses np.signedinteger).
    if isinstance(value, np.datetime64):
        if np.isnat(value):
            _record_missing(value, state, path, column=column, row=row, dtype=dtype)
            return None
        _record_temporal("timestamp", state, path, column=column, row=row, dtype=dtype)
        return _format_timestamp(pd.Timestamp(value), policy)

    if isinstance(value, np.timedelta64):
        if np.isnat(value):
            _record_missing(value, state, path, column=column, row=row, dtype=dtype)
            return None
        _record_temporal("timedelta", state, path, column=column, row=row, dtype=dtype)
        return pd.Timedelta(value).isoformat()

    # Check bool before int because bool subclasses int in Python.
    if isinstance(value, (bool, np.bool_)):
        return bool(value)

    if isinstance(value, (int, np.integer)):
        return _convert_int_with_state(
            int(value), state, path, column=column, row=row, dtype=dtype
        )

    if isinstance(value, np.floating):
        if np.isnan(value):
            _record_missing(value, state, path, column=column, row=row, dtype=dtype)
            return None
        if np.isinf(value):
            return _record_infinity(
                float(value), state, path, column=column, row=row, dtype=dtype
            )
        if isinstance(value, (np.float32, np.float16)):
            if policy.float32_mode == "shortest":
                return float(str(value))
            if state.collector is not None:
                state.collector.add_issue(
                    code="FS011",
                    severity="warning",
                    title="Narrow float widened",
                    message=(
                        f"{type(value).__name__} values widened to float64 "
                        "representation."
                    ),
                    path=path,
                    suggestion=(
                        "Use float32_mode='shortest' (default) to emit shortest "
                        "round-trip decimals."
                    ),
                    column=column,
                    row=row,
                    dtype=dtype or type(value).__name__,
                    raw_value=value,
                    has_raw_value=True,
                    group_key=column if column is not None else _container_group(path),
                )
            return float(value)

        py_float = float(value)
        if _is_extended_precision_dtype(type(value)) and (
            not math.isfinite(py_float) or type(value)(py_float) != value
        ):
            if state.collector is not None:
                state.collector.add_issue(
                    code="FS010",
                    severity="error",
                    title="Extended-precision float loss",
                    message=(
                        "Extended-precision NumPy float cannot be represented in "
                        "float64 without rounding or overflow."
                    ),
                    path=path,
                    suggestion=(
                        "Cast extended-precision floats to float64 or string "
                        "explicitly."
                    ),
                    column=column,
                    row=row,
                    dtype=dtype or type(value).__name__,
                )
            if state.raise_on_error:
                raise ExtendedPrecisionFloatError(path)
            return None
        return py_float

    if isinstance(value, float):
        if math.isnan(value):
            _record_missing(value, state, path, column=column, row=row, dtype=dtype)
            return None
        if math.isinf(value):
            return _record_infinity(
                value, state, path, column=column, row=row, dtype=dtype
            )
        return value

    if isinstance(value, (str, np.str_)):
        return str(value)

    if isinstance(
        value, (pd.Timestamp, datetime.datetime, datetime.date, datetime.time)
    ):
        _record_temporal("timestamp", state, path, column=column, row=row, dtype=dtype)
        return _format_datetime_like(value, policy)

    if isinstance(value, (pd.Timedelta, datetime.timedelta)):
        _record_temporal("timedelta", state, path, column=column, row=row, dtype=dtype)
        return pd.Timedelta(value).isoformat()

    if isinstance(value, pd.Period):
        _record_temporal("period", state, path, column=column, row=row, dtype=dtype)
        return str(value)

    return _UNSUPPORTED


def convert_scalar(value: Any, policy: SerializationPolicy, path: str) -> Any:
    """Convert scalar values to JSON-compatible primitives, or return _UNSUPPORTED."""
    state = _TraversalState(policy=policy, seen=set())
    return _convert_scalar_with_state(value, state, path)


def _convert_key_with_state(
    key: Any,
    state: _TraversalState,
    path: str,
    *,
    column: str | None = None,
) -> Any:
    converted = _convert_scalar_with_state(key, state, path, column=column)
    if converted is _UNSUPPORTED:
        if state.collector is not None:
            state.collector.add_issue(
                code="FS001",
                severity="error",
                title="Unsupported key type",
                message=(
                    f"Unsupported key type '{type(key).__name__}' "
                    "cannot be used in JSON objects."
                ),
                path=path,
                suggestion=(
                    "Flatten MultiIndex or convert keys to strings, integers, "
                    "floats, booleans, or timestamps."
                ),
                column=column,
                dtype=type(key).__name__,
                raw_value=key,
                has_raw_value=True,
            )
        if state.raise_on_error:
            raise UnsupportedTypeError(key, path)
        return _DIAG_SKIP
    return converted


def convert_key(
    key: Any, policy: SerializationPolicy, path: str
) -> str | int | float | bool | None:
    """Convert a dictionary key or DataFrame column label to a JSON-safe scalar."""
    state = _TraversalState(policy=policy, seen=set())
    return _convert_key_with_state(key, state, path)


def _check_depth(depth: int, state: _TraversalState, path: str) -> bool:
    if depth > state.policy.max_depth:
        if state.collector is not None:
            state.collector.add_issue(
                code="FS009",
                severity="error",
                title="Maximum depth exceeded",
                message=(
                    f"Container nesting exceeded max_depth ({state.policy.max_depth})."
                ),
                path=path,
                suggestion=(
                    "Flatten deeply nested structures or increase "
                    "SerializationPolicy(max_depth=...)."
                ),
                group_key="max_depth",
            )
        if state.raise_on_error:
            raise MaxDepthExceededError(state.policy.max_depth, path)
        return False
    return True


def _record_key_collision(
    json_key: str,
    state: _TraversalState,
    path: str,
    *,
    column: str | None = None,
) -> None:
    if state.collector is not None:
        state.collector.add_issue(
            code="FS004",
            severity="error",
            title="Key collision / duplicate column",
            message=(
                f"Key collision detected for {json_key!r}; "
                "later values would overwrite earlier data."
            ),
            path=path,
            suggestion=(
                "Rename duplicate columns or disambiguate colliding dictionary keys."
            ),
            column=column,
            group_key=f"collision:{column or path}:{json_key}",
        )
    if state.raise_on_error:
        raise KeyCollisionError(json_key, path)


def _register_unique_key(
    converted_key: str | int | float | bool | None,
    seen_py_keys: set[Any],
    seen_json_keys: set[str],
    state: _TraversalState,
    path: str,
    *,
    column: str | None = None,
) -> bool:
    json_key = _json_key_repr(converted_key)
    # Check both Python equality (1 == True == 1.0) and JSON key strings.
    if converted_key in seen_py_keys or json_key in seen_json_keys:
        _record_key_collision(json_key, state, path, column=column)
        return False
    seen_py_keys.add(converted_key)
    seen_json_keys.add(json_key)
    return True


def _record_cycle(state: _TraversalState, path: str) -> None:
    if state.collector is not None:
        state.collector.add_issue(
            code="FS008",
            severity="error",
            title="Circular reference",
            message="Circular container reference detected during traversal.",
            path=path,
            suggestion="Break self-referential links before serializing to JSON.",
        )
    if state.raise_on_error:
        raise FrameSafeError(f"Circular reference detected at {path}.")


def _convert_ndarray_inner(
    arr: np.ndarray[Any, Any],
    state: _TraversalState,
    path: str,
    depth: int,
) -> Any:
    policy = state.policy
    if state.collector is not None:
        state.collector.record_dtype(arr.dtype)

    if arr.ndim == 0:
        if arr.dtype.kind in ("M", "m"):
            return _convert_with_state(arr[()], state, path, depth + 1)
        return _convert_with_state(arr.item(), state, path, depth + 1)

    if not _check_depth(depth + arr.ndim, state, path):
        return None

    kind = arr.dtype.kind
    if kind in ("i", "u") and policy.js_safe_integers == "allow":
        if state.collector is not None and arr.size > 0:
            unsafe_mask = _unsafe_int_mask(arr)
            if unsafe_mask.any():
                n_unsafe = int(np.count_nonzero(unsafe_mask))
                state.collector.integers_unsafe_for_js += n_unsafe
                state.collector.add_issue(
                    code="FS003",
                    severity="warning",
                    title="Integer precision risk",
                    message=(
                        "Integer exceeds JavaScript safe range [-(2**53-1), 2**53-1] "
                        "and may lose precision in browser clients."
                    ),
                    path=path,
                    suggestion=(
                        "Cast 64-bit IDs to strings or set "
                        "js_safe_integers='stringify' for browser consumers."
                    ),
                    count=n_unsafe,
                    dtype=str(arr.dtype),
                    group_key=path,
                )
        state.tick(path, arr.size)
        return arr.tolist() if state.build_output else None

    if kind in ("b", "U"):
        state.tick(path, arr.size)
        return arr.tolist() if state.build_output else None

    if (
        kind == "f"
        and not _is_extended_precision_dtype(arr.dtype)
        and not np.isnan(arr).any()
        and not np.isinf(arr).any()
    ):
        if arr.dtype in (np.float32, np.float16):
            if policy.float32_mode == "shortest" and arr.ndim == 1:
                state.tick(path, arr.size)
                return (
                    list(map(float, arr.astype(str).tolist()))
                    if state.build_output
                    else None
                )
        else:
            state.tick(path, arr.size)
            return arr.tolist() if state.build_output else None

    items = [
        _convert_with_state(item, state, f"{path}[{idx}]", depth + 1)
        for idx, item in enumerate(arr)
    ]
    return items if state.build_output else None


def _extract_sequence_values(obj: pd.Series | pd.Index | pd.Categorical) -> Any:
    """Return iterable values preserving np.float32/np.float16 precision."""
    if isinstance(obj, (pd.Series, pd.Index)):
        if obj.dtype in (np.float32, np.float16):
            return obj.to_numpy()
        if isinstance(obj.dtype, pd.Float32Dtype):
            return [
                pd.NA if m else v
                for v, m in zip(obj.array._data, obj.array._mask, strict=True)
            ]
    return obj.tolist()


def _format_multiindex_part(part: Any) -> str:
    if part == "":
        return ""
    if part is None:
        return "null"
    if isinstance(part, bool):
        return "true" if part else "false"
    return str(part)


def _convert_series_data(
    series: pd.Series,
    state: _TraversalState,
    path: str,
    depth: int,
    *,
    col_key: Any,
    col_label: str,
    can_vectorize: bool,
    cell_path_prefix: str,
) -> list[Any] | None:
    """Convert one DataFrame data or index Series using fast or slow path."""
    col_dtype = str(series.dtype)
    if state.collector is not None:
        state.collector.record_dtype(col_dtype)

    row_count = len(series)
    if can_vectorize:
        vec_result = convert_series_vectorized(
            series,
            state,
            path,
            col_key,
            col_label,
            col_suffix=cell_path_prefix,
        )
        if vec_result is not _FALLBACK_TO_SLOW:
            state.tick(path, row_count)
            return vec_result if state.build_output else None

    col_values = _extract_sequence_values(series)
    slow_col: list[Any] | None = [] if state.build_output else None
    for row_idx, item in enumerate(col_values):
        converted = _convert_with_state(
            item,
            state,
            f"{path}[{row_idx}]{cell_path_prefix}",
            depth + 1,
            column=col_label,
            row=row_idx,
            dtype=col_dtype,
        )
        if slow_col is not None:
            slow_col.append(converted)
    return slow_col


def _register_nested_path(
    key_path: list[Any],
    root_node: tuple[set[Any], dict[str, Any]],
    state: _TraversalState,
    col_path: str,
    col_label: str,
) -> bool:
    """Validate and register a MultiIndex key path in a nested dictionary trie."""
    cur_py, cur_json = root_node
    for lvl_idx, part in enumerate(key_path):
        json_k = _json_key_repr(part)
        is_last = lvl_idx == len(key_path) - 1
        existing = cur_json.get(json_k)
        if existing is None:
            if part in cur_py:
                _record_key_collision(json_k, state, col_path, column=col_label)
                return False
            cur_py.add(part)
            if is_last:
                cur_json[json_k] = _TRIE_LEAF
                return True
            child_node: tuple[set[Any], dict[str, Any]] = (set(), {})
            cur_json[json_k] = child_node
            cur_py, cur_json = child_node
        else:
            if is_last or existing is _TRIE_LEAF:
                _record_key_collision(json_k, state, col_path, column=col_label)
                return False
            cur_py, cur_json = existing
    return True


def _convert_dataframe(
    df: pd.DataFrame,
    state: _TraversalState,
    path: str,
    depth: int,
) -> list[dict[Any, Any]] | None:
    row_count = len(df)
    has_meaningful_index = row_count > 0 and not _is_default_range_index(df.index)

    if has_meaningful_index:
        if state.policy.index == "error":
            if state.collector is not None:
                state.collector.add_issue(
                    code="FS007",
                    severity="error",
                    title="Non-default index not allowed",
                    message=(
                        "Non-default DataFrame index labels are disallowed "
                        "under index='error'."
                    ),
                    path=f"{path}.index",
                    suggestion=(
                        "Pass index='include' (default) to preserve labels, "
                        "index='drop' to omit them, or call df.reset_index()."
                    ),
                    count=len(df.index),
                    dtype=str(df.index.dtype),
                )
            if state.raise_on_error:
                raise NonDefaultIndexError(f"{path}.index")
        elif state.policy.index == "drop" and state.collector is not None:
            state.collector.dropped_index_labels += len(df.index)
            state.collector.add_issue(
                code="FS007",
                severity="warning",
                title="Dropped index labels",
                message=(
                    "Meaningful DataFrame index labels are omitted under index='drop'."
                ),
                path=f"{path}.index",
                suggestion=(
                    "Use index='include' (default) or df.reset_index() before "
                    "serializing if index labels should be preserved."
                ),
                count=len(df.index),
                dtype=str(df.index.dtype),
            )

    root_seen_py: set[Any] = set()
    root_seen_json: dict[str, Any] = {}

    index_specs: list[tuple[Any, str, pd.Series, str]] = []
    if has_meaningful_index and state.policy.index == "include":
        if isinstance(df.index, pd.MultiIndex):
            idx_pairs = [
                (
                    df.index.names[lvl]
                    if df.index.names[lvl] is not None
                    else f"level_{lvl}",
                    pd.Series(df.index.get_level_values(lvl)),
                )
                for lvl in range(df.index.nlevels)
            ]
        else:
            idx_name = df.index.name if df.index.name is not None else "index"
            idx_pairs = [(idx_name, pd.Series(df.index))]

        for raw_idx_key, idx_series in idx_pairs:
            idx_path = f"{path}.index"
            idx_label = str(raw_idx_key)
            idx_key = _convert_key_with_state(
                raw_idx_key, state, idx_path, column=idx_label
            )
            if idx_key is not _DIAG_SKIP:
                json_idx_key = _json_key_repr(idx_key)
                if idx_key in root_seen_py or json_idx_key in root_seen_json:
                    _record_key_collision(
                        json_idx_key, state, idx_path, column=idx_label
                    )
                    idx_key = _DIAG_SKIP
                else:
                    root_seen_py.add(idx_key)
                    root_seen_json[json_idx_key] = _TRIE_LEAF
            index_specs.append((idx_key, idx_label, idx_series, f"[{idx_key!r}]"))

    is_multiindex_cols = isinstance(df.columns, pd.MultiIndex)
    is_nested = is_multiindex_cols and state.policy.multiindex_mode == "nest"
    col_specs: list[tuple[Any, str, list[Any] | None, str]] = []
    # Flat/joined columns: (col_key, col_label, None, cell_path_prefix).
    # Nested MultiIndex columns: (col_key_label, col_label, key_path, cell_path_prefix).

    for col_idx, col in enumerate(df.columns):
        col_path = f"{path}.columns[{col_idx}]"
        if is_multiindex_cols:
            raw_tuple = col if isinstance(col, tuple) else (col,)
            converted_parts: list[Any] = []
            col_label = state.policy.multiindex_sep.join(
                str(p) for p in raw_tuple if p != ""
            ) or str(raw_tuple)
            part_ok = True
            for part in raw_tuple:
                if isinstance(part, str):
                    converted_parts.append(part)
                else:
                    c_part = _convert_key_with_state(
                        part, state, col_path, column=col_label
                    )
                    if c_part is _DIAG_SKIP:
                        part_ok = False
                        break
                    converted_parts.append(c_part)

            if not part_ok:
                col_specs.append((_DIAG_SKIP, col_label, None, f"[{col_label!r}]"))
                continue

            if is_nested:
                key_path = list(converted_parts)
                while len(key_path) > 1 and key_path[-1] == "":
                    key_path.pop()
                if not _check_depth(depth + len(key_path), state, col_path):
                    col_specs.append((_DIAG_SKIP, col_label, None, ""))
                    continue
                ok = _register_nested_path(
                    key_path,
                    (root_seen_py, root_seen_json),
                    state,
                    col_path,
                    col_label,
                )
                cell_suffix = "".join(f"[{p!r}]" for p in key_path)
                col_specs.append(
                    (
                        col_label if ok else _DIAG_SKIP,
                        col_label,
                        key_path if ok else None,
                        cell_suffix,
                    )
                )
            else:
                non_empty = [
                    _format_multiindex_part(p) for p in converted_parts if p != ""
                ]
                joined = (
                    state.policy.multiindex_sep.join(non_empty) if non_empty else ""
                )
                json_k = _json_key_repr(joined)
                if joined in root_seen_py or json_k in root_seen_json:
                    _record_key_collision(json_k, state, col_path, column=joined)
                    col_key: Any = _DIAG_SKIP
                else:
                    root_seen_py.add(joined)
                    root_seen_json[json_k] = _TRIE_LEAF
                    col_key = joined
                col_specs.append((col_key, joined, None, f"[{col_key!r}]"))
        else:
            col_label = str(col)
            col_key = _convert_key_with_state(col, state, col_path, column=col_label)
            if col_key is not _DIAG_SKIP:
                json_k = _json_key_repr(col_key)
                if col_key in root_seen_py or json_k in root_seen_json:
                    _record_key_collision(json_k, state, col_path, column=col_label)
                    col_key = _DIAG_SKIP
                else:
                    root_seen_py.add(col_key)
                    root_seen_json[json_k] = _TRIE_LEAF
            col_specs.append((col_key, col_label, None, f"[{col_key!r}]"))

    if row_count == 0:
        return [] if state.build_output else None

    total_cols = len(index_specs) + len(col_specs)
    has_custom_handlers = bool(state.policy.type_handlers or state.global_handlers)
    within_max_objects = (
        state.policy.max_objects is None
        or state.object_count + row_count * total_cols <= state.policy.max_objects
    )
    can_vectorize = (
        not state.force_slow_path and not has_custom_handlers and within_max_objects
    )

    index_outputs: list[tuple[Any, list[Any]]] = []
    for idx_key, idx_label, idx_series, idx_suffix in index_specs:
        converted_col = _convert_series_data(
            idx_series,
            state,
            path,
            depth,
            col_key=idx_key,
            col_label=idx_label,
            can_vectorize=can_vectorize,
            cell_path_prefix=idx_suffix,
        )
        if (
            state.build_output
            and idx_key is not _DIAG_SKIP
            and converted_col is not None
        ):
            index_outputs.append((idx_key, converted_col))

    flat_outputs: list[tuple[Any, list[Any]]] = []
    nested_outputs: list[tuple[list[Any], list[Any]]] = []
    for col_idx, (col_key, col_label, key_path, cell_suffix) in enumerate(col_specs):
        series = df.iloc[:, col_idx]
        converted_col = _convert_series_data(
            series,
            state,
            path,
            depth,
            col_key=col_key,
            col_label=col_label,
            can_vectorize=can_vectorize,
            cell_path_prefix=cell_suffix,
        )
        if not state.build_output or col_key is _DIAG_SKIP or converted_col is None:
            continue
        if key_path is not None:
            nested_outputs.append((key_path, converted_col))
        else:
            flat_outputs.append((col_key, converted_col))

    if not state.build_output:
        return None

    if not is_nested:
        all_flat = [*index_outputs, *flat_outputs]
        if not all_flat:
            return [{} for _ in range(row_count)]
        out_keys = [k for k, _ in all_flat]
        out_cols = [c for _, c in all_flat]
        return [dict(zip(out_keys, row)) for row in zip(*out_cols)]  # noqa: B905

    rows: list[dict[Any, Any]] = []
    for row_idx in range(row_count):
        record: dict[Any, Any] = {}
        for idx_key, idx_vals in index_outputs:
            record[idx_key] = idx_vals[row_idx]
        for key_path, col_vals in nested_outputs:
            target = record
            for part in key_path[:-1]:
                nxt = target.get(part)
                if nxt is None:
                    nxt = {}
                    target[part] = nxt
                target = nxt
            target[key_path[-1]] = col_vals[row_idx]
        rows.append(record)
    return rows


def _convert_dict(
    mapping: dict[Any, Any],
    state: _TraversalState,
    path: str,
    depth: int,
) -> dict[Any, Any] | None:
    out: dict[Any, Any] | None = {} if state.build_output else None
    seen_py_keys: set[Any] = set()
    seen_json_keys: set[str] = set()
    for k, v in mapping.items():
        key_path = f"{path}.<key>"
        converted_key = _convert_key_with_state(k, state, key_path)
        key_ok = converted_key is not _DIAG_SKIP and _register_unique_key(
            converted_key, seen_py_keys, seen_json_keys, state, key_path
        )
        converted_val = _convert_with_state(v, state, f"{path}[{k!r}]", depth + 1)
        if out is not None and key_ok:
            out[converted_key] = converted_val
    return out


def _convert_with_state(
    value: Any,
    state: _TraversalState,
    path: str,
    depth: int,
    *,
    column: str | None = None,
    row: int | None = None,
    dtype: str | None = None,
) -> Any:
    state.tick(path)

    custom_handler = _find_custom_handler(value, state.policy, state.global_handlers)
    if custom_handler is not None:
        if not _check_depth(depth + 1, state, path):
            return None
        obj_id = id(value)
        if obj_id in state.seen:
            _record_cycle(state, path)
            return None
        _record_converted_type(
            state, type(value).__name__, path, column=column, row=row, dtype=dtype
        )
        state.seen.add(obj_id)
        try:
            try:
                converted_custom = custom_handler(value)
            except Exception as exc:
                if state.raise_on_error:
                    raise
                _record_handler_error(
                    state, value, exc, path, column=column, row=row, dtype=dtype
                )
                return None
            return _convert_with_state(
                converted_custom,
                state,
                path,
                depth + 1,
                column=column,
                row=row,
                dtype=dtype,
            )
        finally:
            state.seen.remove(obj_id)

    if isinstance(value, enum.Enum):
        if not _check_depth(depth + 1, state, path):
            return None
        _record_converted_type(
            state, type(value).__name__, path, column=column, row=row, dtype=dtype
        )
        return _convert_with_state(
            value.value, state, path, depth + 1, column=column, row=row, dtype=dtype
        )

    scalar = _convert_scalar_with_state(
        value, state, path, column=column, row=row, dtype=dtype
    )
    if scalar is not _UNSUPPORTED:
        return scalar

    if isinstance(value, np.ndarray):
        _record_converted_type(
            state, "ndarray", path, dtype=str(value.dtype), emit_issue=False
        )
        if (value.ndim > 0 or value.dtype.kind == "O") and not _check_depth(
            depth + 1, state, path
        ):
            return None

        if value.dtype.kind == "O":
            obj_id = id(value)
            if obj_id in state.seen:
                _record_cycle(state, path)
                return None
            state.seen.add(obj_id)
            try:
                return _convert_ndarray_inner(value, state, path, depth)
            finally:
                state.seen.remove(obj_id)
        return _convert_ndarray_inner(value, state, path, depth)

    if isinstance(value, pd.DataFrame):
        _record_converted_type(state, "DataFrame", path, emit_issue=False)
        if not _check_depth(depth + 1, state, path):
            return None
        obj_id = id(value)
        if obj_id in state.seen:
            _record_cycle(state, path)
            return None
        state.seen.add(obj_id)
        try:
            return _convert_dataframe(value, state, path, depth)
        finally:
            state.seen.remove(obj_id)

    if isinstance(value, (pd.Series, pd.Index, pd.Categorical)):
        _record_converted_type(
            state, type(value).__name__, path, dtype=str(value.dtype), emit_issue=False
        )
        if not _check_depth(depth + 1, state, path):
            return None
        obj_id = id(value)
        if obj_id in state.seen:
            _record_cycle(state, path)
            return None
        if state.collector is not None:
            state.collector.record_dtype(value.dtype)
        if (
            isinstance(value, pd.Series)
            and len(value) > 0
            and not _is_default_range_index(value.index)
        ):
            if state.policy.index == "error":
                if state.collector is not None:
                    state.collector.add_issue(
                        code="FS007",
                        severity="error",
                        title="Non-default index not allowed",
                        message=(
                            "Non-default Series index labels cannot be omitted "
                            "under index='error'."
                        ),
                        path=f"{path}.index",
                        suggestion=(
                            "Convert the Series with .to_dict() or pass "
                            "index='drop' / index='include'."
                        ),
                        count=len(value.index),
                        dtype=str(value.index.dtype),
                    )
                if state.raise_on_error:
                    raise NonDefaultIndexError(f"{path}.index")
            elif state.collector is not None:
                state.collector.dropped_index_labels += len(value.index)
                state.collector.add_issue(
                    code="FS007",
                    severity="warning",
                    title="Dropped index labels",
                    message=(
                        "Meaningful Series index labels are omitted in list output."
                    ),
                    path=f"{path}.index",
                    suggestion=(
                        "Convert the Series with .to_dict() or .reset_index() "
                        "if labels are needed."
                    ),
                    count=len(value.index),
                    dtype=str(value.index.dtype),
                )
        state.seen.add(obj_id)
        try:
            items = [
                _convert_with_state(item, state, f"{path}[{idx}]", depth + 1)
                for idx, item in enumerate(_extract_sequence_values(value))
            ]
            return items if state.build_output else None
        finally:
            state.seen.remove(obj_id)

    if isinstance(value, dict):
        if not _check_depth(depth + 1, state, path):
            return None
        obj_id = id(value)
        if obj_id in state.seen:
            _record_cycle(state, path)
            return None
        state.seen.add(obj_id)
        try:
            return _convert_dict(value, state, path, depth)
        finally:
            state.seen.remove(obj_id)

    if isinstance(value, (list, tuple)):
        if not _check_depth(depth + 1, state, path):
            return None
        obj_id = id(value)
        if obj_id in state.seen:
            _record_cycle(state, path)
            return None
        state.seen.add(obj_id)
        try:
            items = [
                _convert_with_state(item, state, f"{path}[{idx}]", depth + 1)
                for idx, item in enumerate(value)
            ]
            return items if state.build_output else None
        finally:
            state.seen.remove(obj_id)

    if isinstance(value, (set, frozenset)):
        if not _check_depth(depth + 1, state, path):
            return None
        _record_converted_type(
            state, type(value).__name__, path, column=column, row=row, dtype=dtype
        )
        try:
            ordered = sorted(value)
        except TypeError:
            ordered = list(value)
        items = [
            _convert_with_state(item, state, f"{path}[{idx}]", depth + 1)
            for idx, item in enumerate(ordered)
        ]
        return items if state.build_output else None

    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        if not _check_depth(depth + 1, state, path):
            return None
        obj_id = id(value)
        if obj_id in state.seen:
            _record_cycle(state, path)
            return None
        _record_converted_type(
            state, type(value).__name__, path, column=column, row=row, dtype=dtype
        )
        state.seen.add(obj_id)
        try:
            dc_dict = {
                f.name: getattr(value, f.name) for f in dataclasses.fields(value)
            }
            return _convert_dict(dc_dict, state, path, depth)
        finally:
            state.seen.remove(obj_id)

    pydantic_mod = sys.modules.get("pydantic")
    if pydantic_mod is not None and isinstance(value, pydantic_mod.BaseModel):
        if not _check_depth(depth + 1, state, path):
            return None
        obj_id = id(value)
        if obj_id in state.seen:
            _record_cycle(state, path)
            return None
        _record_converted_type(
            state, type(value).__name__, path, column=column, row=row, dtype=dtype
        )
        state.seen.add(obj_id)
        try:
            decs = getattr(type(value), "__pydantic_decorators__", None)
            has_custom_ser = bool(
                decs is not None
                and (
                    getattr(decs, "model_serializers", None)
                    or getattr(decs, "field_serializers", None)
                    or getattr(decs, "computed_fields", None)
                )
            )
            if has_custom_ser:
                try:
                    dumped = value.model_dump(mode="python")
                except Exception as exc:
                    if state.raise_on_error:
                        raise
                    _record_handler_error(
                        state, value, exc, path, column=column, row=row, dtype=dtype
                    )
                    return None
                if isinstance(dumped, dict):
                    return _convert_dict(dumped, state, path, depth)
                return _convert_with_state(
                    dumped,
                    state,
                    path,
                    depth + 1,
                    column=column,
                    row=row,
                    dtype=dtype,
                )

            model_fields = getattr(type(value), "model_fields", None)
            if model_fields is not None:
                raw_dict: dict[Any, Any] = {
                    field_name: getattr(value, field_name)
                    for field_name in model_fields
                }
                extra_fields = getattr(value, "model_extra", None)
                if isinstance(extra_fields, dict):
                    for k, v in extra_fields.items():
                        if k not in raw_dict:
                            raw_dict[k] = v
                return _convert_dict(raw_dict, state, path, depth)

            try:
                dumped = value.model_dump(mode="python")
            except Exception as exc:
                if state.raise_on_error:
                    raise
                _record_handler_error(
                    state, value, exc, path, column=column, row=row, dtype=dtype
                )
                return None
            if isinstance(dumped, dict):
                return _convert_dict(dumped, state, path, depth)
            return _convert_with_state(dumped, state, path, depth + 1)
        finally:
            state.seen.remove(obj_id)

    if state.collector is not None:
        state.collector.add_issue(
            code="FS001",
            severity="error",
            title="Unsupported type",
            message=(
                f"Unsupported type '{type(value).__name__}' "
                "cannot be serialized to JSON."
            ),
            path=path,
            suggestion=(
                "Convert the unsupported object to a standard Python, "
                "NumPy, or Pandas type."
            ),
            column=column,
            row=row,
            dtype=dtype or type(value).__name__,
            raw_value=value,
            has_raw_value=True,
            group_key=column if column is not None else path,
        )
    if state.raise_on_error:
        raise UnsupportedTypeError(value, path)
    return None


def convert_value(
    value: Any,
    policy: SerializationPolicy,
    path: str = "$",
    seen: set[int] | None = None,
    depth: int = 0,
) -> Any:
    """Recursively convert Python, Pandas, and NumPy values into JSON-safe types."""
    state = _TraversalState(policy=policy, seen=seen if seen is not None else set())
    return _convert_with_state(value, state, path, depth)


def run_traversal(
    value: Any,
    policy: SerializationPolicy,
    *,
    collect_diagnostics: bool,
    raise_on_error: bool,
    build_output: bool,
    max_issues: int = 100,
    include_values: bool = False,
) -> tuple[Any, DiagnosticCollector | None]:
    """Execute the shared conversion and diagnostic traversal."""
    collector = (
        DiagnosticCollector(max_issues=max_issues, include_values=include_values)
        if collect_diagnostics
        else None
    )
    state = _TraversalState(
        policy=policy,
        seen=set(),
        collector=collector,
        raise_on_error=raise_on_error,
        build_output=build_output,
    )
    try:
        output = _convert_with_state(value, state, "$", 0)
    except _AbortInspection:
        output = None
    return output, collector
