"""Type converters for Pandas, NumPy, datetime, and nested Python values."""

from __future__ import annotations

import datetime
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .config import JS_MAX_SAFE_INTEGER, SerializationPolicy
from .exceptions import (
    ExtendedPrecisionFloatError,
    FrameSafeError,
    KeyCollisionError,
    MaxDepthExceededError,
    MaxObjectsExceededError,
    MissingValueError,
    NonFiniteValueError,
    UnsafeIntegerError,
    UnsupportedTypeError,
)

_NAT_TYPE = type(pd.NaT)
_UNSUPPORTED = object()
_EPOCH_UTC = datetime.datetime(1970, 1, 1, tzinfo=datetime.timezone.utc)


@dataclass(slots=True)
class _TraversalState:
    policy: SerializationPolicy
    seen: set[int]
    object_count: int = 0

    def tick(self, path: str, count: int = 1) -> None:
        self.object_count += count
        limit = self.policy.max_objects
        if limit is not None and self.object_count > limit:
            raise MaxObjectsExceededError(limit, path)


def _check_depth(depth: int, policy: SerializationPolicy, path: str) -> None:
    if depth > policy.max_depth:
        raise MaxDepthExceededError(policy.max_depth, path)


def _handle_missing(value: object, policy: SerializationPolicy, path: str) -> None:
    if policy.nan_mode == "error":
        raise MissingValueError(value, path)
    return None


def _handle_infinity(
    value: float, policy: SerializationPolicy, path: str
) -> str | None:
    if policy.inf_mode == "null":
        return None
    if policy.inf_mode == "string":
        return "-Infinity" if value < 0 else "Infinity"
    raise NonFiniteValueError(value, path)


def _is_extended_precision_dtype(dtype: Any) -> bool:
    return int(np.finfo(dtype).nmant) > 52


def _convert_float(
    value: float, policy: SerializationPolicy, path: str
) -> float | str | None:
    if math.isnan(value):
        return _handle_missing(value, policy, path)
    if math.isinf(value):
        return _handle_infinity(value, policy, path)
    return value


def _convert_numpy_float(
    value: np.floating[Any], policy: SerializationPolicy, path: str
) -> float | str | None:
    if np.isnan(value):
        return _handle_missing(value, policy, path)
    if np.isinf(value):
        return _handle_infinity(float(value), policy, path)
    py_float = float(value)
    if _is_extended_precision_dtype(type(value)) and (
        not math.isfinite(py_float) or type(value)(py_float) != value
    ):
        raise ExtendedPrecisionFloatError(path)
    return py_float


def _convert_int(value: int, policy: SerializationPolicy, path: str) -> int | str:
    if abs(value) > JS_MAX_SAFE_INTEGER:
        if policy.js_safe_integers == "error":
            raise UnsafeIntegerError(path)
        if policy.js_safe_integers == "stringify":
            return str(value)
    return value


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


def _register_unique_key(
    converted_key: str | int | float | bool | None,
    seen_py_keys: set[Any],
    seen_json_keys: set[str],
    path: str,
) -> None:
    json_key = _json_key_repr(converted_key)
    # Check both Python equality (1 == True == 1.0) and JSON key strings.
    if converted_key in seen_py_keys or json_key in seen_json_keys:
        raise KeyCollisionError(json_key, path)
    seen_py_keys.add(converted_key)
    seen_json_keys.add(json_key)


def convert_scalar(value: Any, policy: SerializationPolicy, path: str) -> Any:
    """Convert scalar values to JSON-compatible primitives, or return _UNSUPPORTED."""
    if value is None:
        return None

    if value is pd.NA or value is pd.NaT or isinstance(value, _NAT_TYPE):
        return _handle_missing(value, policy, path)

    # Check datetime64/timedelta64 before np.integer
    # (timedelta64 subclasses np.signedinteger).
    if isinstance(value, np.datetime64):
        if np.isnat(value):
            return _handle_missing(value, policy, path)
        return _format_timestamp(pd.Timestamp(value), policy)

    if isinstance(value, np.timedelta64):
        if np.isnat(value):
            return _handle_missing(value, policy, path)
        return pd.Timedelta(value).isoformat()

    # Check bool before int because bool subclasses int in Python.
    if isinstance(value, (bool, np.bool_)):
        return bool(value)

    if isinstance(value, (int, np.integer)):
        return _convert_int(int(value), policy, path)

    if isinstance(value, np.floating):
        return _convert_numpy_float(value, policy, path)

    if isinstance(value, float):
        return _convert_float(value, policy, path)

    if isinstance(value, (str, np.str_)):
        return str(value)

    if isinstance(
        value, (pd.Timestamp, datetime.datetime, datetime.date, datetime.time)
    ):
        return _format_datetime_like(value, policy)

    if isinstance(value, (pd.Timedelta, datetime.timedelta)):
        return pd.Timedelta(value).isoformat()

    if isinstance(value, pd.Period):
        return str(value)

    return _UNSUPPORTED


def convert_key(
    key: Any, policy: SerializationPolicy, path: str
) -> str | int | float | bool | None:
    """Convert a dictionary key or DataFrame column label to a JSON-safe scalar."""
    converted = convert_scalar(key, policy, path)
    if converted is _UNSUPPORTED:
        raise UnsupportedTypeError(key, path)
    return converted


def _convert_ndarray_inner(
    arr: np.ndarray[Any, Any],
    state: _TraversalState,
    path: str,
    depth: int,
) -> Any:
    policy = state.policy
    if arr.ndim == 0:
        if arr.dtype.kind in ("M", "m"):
            return _convert_with_state(arr[()], state, path, depth + 1)
        return _convert_with_state(arr.item(), state, path, depth + 1)

    if depth + arr.ndim > policy.max_depth:
        raise MaxDepthExceededError(policy.max_depth, path)

    kind = arr.dtype.kind
    if kind in ("i", "u") and policy.js_safe_integers == "allow":
        state.tick(path, arr.size)
        return arr.tolist()
    if kind in ("b", "U"):
        state.tick(path, arr.size)
        return arr.tolist()
    if (
        kind == "f"
        and not _is_extended_precision_dtype(arr.dtype)
        and not np.isnan(arr).any()
        and not np.isinf(arr).any()
    ):
        state.tick(path, arr.size)
        return arr.tolist()

    return [
        _convert_with_state(item, state, f"{path}[{idx}]", depth + 1)
        for idx, item in enumerate(arr)
    ]


def _convert_dataframe(
    df: pd.DataFrame,
    state: _TraversalState,
    path: str,
    depth: int,
) -> list[dict[Any, Any]]:
    policy = state.policy
    col_keys: list[str | int | float | bool | None] = []
    seen_py_keys: set[Any] = set()
    seen_json_keys: set[str] = set()
    for col_idx, col in enumerate(df.columns):
        col_path = f"{path}.columns[{col_idx}]"
        col_key = convert_key(col, policy, col_path)
        _register_unique_key(col_key, seen_py_keys, seen_json_keys, col_path)
        col_keys.append(col_key)

    row_count = len(df)
    if row_count == 0:
        return []

    records: list[dict[Any, Any]] = [{} for _ in range(row_count)]

    for col_idx, col_key in enumerate(col_keys):
        col_values = df.iloc[:, col_idx].tolist()
        for row_idx, item in enumerate(col_values):
            records[row_idx][col_key] = _convert_with_state(
                item,
                state,
                f"{path}[{row_idx}][{col_key!r}]",
                depth + 1,
            )

    return records


def _convert_dict(
    mapping: dict[Any, Any],
    state: _TraversalState,
    path: str,
    depth: int,
) -> dict[Any, Any]:
    policy = state.policy
    out: dict[Any, Any] = {}
    seen_py_keys: set[Any] = set()
    seen_json_keys: set[str] = set()
    for k, v in mapping.items():
        key_path = f"{path}.<key>"
        converted_key = convert_key(k, policy, key_path)
        _register_unique_key(converted_key, seen_py_keys, seen_json_keys, key_path)
        out[converted_key] = _convert_with_state(v, state, f"{path}[{k!r}]", depth + 1)
    return out


def _convert_with_state(
    value: Any,
    state: _TraversalState,
    path: str,
    depth: int,
) -> Any:
    policy = state.policy
    state.tick(path)
    scalar = convert_scalar(value, policy, path)
    if scalar is not _UNSUPPORTED:
        return scalar

    if isinstance(value, np.ndarray):
        if value.ndim > 0 or value.dtype.kind == "O":
            _check_depth(depth + 1, policy, path)

        if value.dtype.kind == "O":
            obj_id = id(value)
            if obj_id in state.seen:
                raise FrameSafeError(f"Circular reference detected at {path}.")
            state.seen.add(obj_id)
            try:
                return _convert_ndarray_inner(value, state, path, depth)
            finally:
                state.seen.remove(obj_id)
        return _convert_ndarray_inner(value, state, path, depth)

    if isinstance(value, pd.DataFrame):
        _check_depth(depth + 1, policy, path)
        obj_id = id(value)
        if obj_id in state.seen:
            raise FrameSafeError(f"Circular reference detected at {path}.")
        state.seen.add(obj_id)
        try:
            return _convert_dataframe(value, state, path, depth)
        finally:
            state.seen.remove(obj_id)

    if isinstance(value, (pd.Series, pd.Index, pd.Categorical)):
        _check_depth(depth + 1, policy, path)
        obj_id = id(value)
        if obj_id in state.seen:
            raise FrameSafeError(f"Circular reference detected at {path}.")
        state.seen.add(obj_id)
        try:
            return [
                _convert_with_state(item, state, f"{path}[{idx}]", depth + 1)
                for idx, item in enumerate(value.tolist())
            ]
        finally:
            state.seen.remove(obj_id)

    if isinstance(value, dict):
        _check_depth(depth + 1, policy, path)
        obj_id = id(value)
        if obj_id in state.seen:
            raise FrameSafeError(f"Circular reference detected at {path}.")
        state.seen.add(obj_id)
        try:
            return _convert_dict(value, state, path, depth)
        finally:
            state.seen.remove(obj_id)

    if isinstance(value, (list, tuple)):
        _check_depth(depth + 1, policy, path)
        obj_id = id(value)
        if obj_id in state.seen:
            raise FrameSafeError(f"Circular reference detected at {path}.")
        state.seen.add(obj_id)
        try:
            return [
                _convert_with_state(item, state, f"{path}[{idx}]", depth + 1)
                for idx, item in enumerate(value)
            ]
        finally:
            state.seen.remove(obj_id)

    raise UnsupportedTypeError(value, path)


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
