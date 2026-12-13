"""Type converters for Pandas, NumPy, datetime, and nested Python values."""

from __future__ import annotations

import datetime
import math
from typing import Any

import numpy as np
import pandas as pd

from .config import SerializationPolicy
from .exceptions import (
    FrameSafeError,
    KeyCollisionError,
    MaxDepthExceededError,
    MissingValueError,
    NonFiniteValueError,
    UnsupportedTypeError,
)

_NAT_TYPE = type(pd.NaT)
_UNSUPPORTED = object()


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


def _convert_float(
    value: float, policy: SerializationPolicy, path: str
) -> float | str | None:
    if math.isnan(value):
        return _handle_missing(value, policy, path)
    if math.isinf(value):
        return _handle_infinity(value, policy, path)
    return value


def _timestamp_to_epoch_ms(ts: pd.Timestamp) -> int:
    # Convert via ms-precision datetime64 to avoid ns overflow outside 1677-2262.
    return int(ts.as_unit("ms").asm8.view("i8"))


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
            dt = (
                value
                if value.tzinfo is not None
                else value.replace(tzinfo=datetime.timezone.utc)
            )
            return round(dt.timestamp() * 1000)
        if isinstance(value, datetime.date):
            dt = datetime.datetime(
                value.year, value.month, value.day, tzinfo=datetime.timezone.utc
            )
            return round(dt.timestamp() * 1000)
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
        return int(value)

    if isinstance(value, (float, np.floating)):
        return _convert_float(float(value), policy, path)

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


def convert_ndarray(
    arr: np.ndarray[Any, Any],
    policy: SerializationPolicy,
    path: str,
    seen: set[int],
    depth: int,
) -> Any:
    """Convert a 0-D or N-D NumPy array without mutating it."""
    if arr.ndim == 0:
        if arr.dtype.kind in ("M", "m"):
            return convert_value(arr[()], policy, path, seen, depth)
        return convert_value(arr.item(), policy, path, seen, depth)

    if depth + arr.ndim > policy.max_depth:
        raise MaxDepthExceededError(policy.max_depth, path)

    kind = arr.dtype.kind
    if kind in ("i", "u", "b", "U"):
        return arr.tolist()
    if kind == "f" and not np.isnan(arr).any() and not np.isinf(arr).any():
        return arr.tolist()

    return [
        convert_value(item, policy, f"{path}[{idx}]", seen, depth + 1)
        for idx, item in enumerate(arr)
    ]


def convert_dataframe(
    df: pd.DataFrame,
    policy: SerializationPolicy,
    path: str,
    seen: set[int],
    depth: int,
) -> list[dict[Any, Any]]:
    """Convert a Pandas DataFrame into a list of JSON-compatible record dicts."""
    col_keys: list[str | int | float | bool | None] = []
    seen_json_keys: set[str] = set()
    for col_idx, col in enumerate(df.columns):
        col_path = f"{path}.columns[{col_idx}]"
        col_key = convert_key(col, policy, col_path)
        json_key = _json_key_repr(col_key)
        if json_key in seen_json_keys:
            raise KeyCollisionError(json_key, col_path)
        seen_json_keys.add(json_key)
        col_keys.append(col_key)

    row_count = len(df)
    if row_count == 0:
        return []

    records: list[dict[Any, Any]] = [{} for _ in range(row_count)]

    for col_idx, col_key in enumerate(col_keys):
        col_values = df.iloc[:, col_idx].tolist()
        for row_idx, item in enumerate(col_values):
            records[row_idx][col_key] = convert_value(
                item,
                policy,
                f"{path}[{row_idx}][{col_key!r}]",
                seen,
                depth + 1,
            )

    return records


def _convert_dict(
    mapping: dict[Any, Any],
    policy: SerializationPolicy,
    path: str,
    seen: set[int],
    depth: int,
) -> dict[Any, Any]:
    out: dict[Any, Any] = {}
    seen_json_keys: set[str] = set()
    for k, v in mapping.items():
        key_path = f"{path}.<key>"
        converted_key = convert_key(k, policy, key_path)
        json_key = _json_key_repr(converted_key)
        if json_key in seen_json_keys:
            raise KeyCollisionError(json_key, key_path)
        seen_json_keys.add(json_key)
        out[converted_key] = convert_value(v, policy, f"{path}[{k!r}]", seen, depth + 1)
    return out


def convert_value(
    value: Any,
    policy: SerializationPolicy,
    path: str,
    seen: set[int],
    depth: int = 0,
) -> Any:
    """Recursively convert Python, Pandas, and NumPy values into JSON-safe types."""
    scalar = convert_scalar(value, policy, path)
    if scalar is not _UNSUPPORTED:
        return scalar

    if isinstance(value, np.ndarray):
        if value.ndim > 0:
            _check_depth(depth + 1, policy, path)
        return convert_ndarray(value, policy, path, seen, depth)

    if isinstance(value, pd.DataFrame):
        _check_depth(depth + 1, policy, path)
        obj_id = id(value)
        if obj_id in seen:
            raise FrameSafeError(f"Circular reference detected at {path}.")
        seen.add(obj_id)
        try:
            return convert_dataframe(value, policy, path, seen, depth)
        finally:
            seen.remove(obj_id)

    if isinstance(value, (pd.Series, pd.Index, pd.Categorical)):
        _check_depth(depth + 1, policy, path)
        obj_id = id(value)
        if obj_id in seen:
            raise FrameSafeError(f"Circular reference detected at {path}.")
        seen.add(obj_id)
        try:
            return [
                convert_value(item, policy, f"{path}[{idx}]", seen, depth + 1)
                for idx, item in enumerate(value.tolist())
            ]
        finally:
            seen.remove(obj_id)

    if isinstance(value, dict):
        _check_depth(depth + 1, policy, path)
        obj_id = id(value)
        if obj_id in seen:
            raise FrameSafeError(f"Circular reference detected at {path}.")
        seen.add(obj_id)
        try:
            return _convert_dict(value, policy, path, seen, depth)
        finally:
            seen.remove(obj_id)

    if isinstance(value, (list, tuple)):
        _check_depth(depth + 1, policy, path)
        obj_id = id(value)
        if obj_id in seen:
            raise FrameSafeError(f"Circular reference detected at {path}.")
        seen.add(obj_id)
        try:
            return [
                convert_value(item, policy, f"{path}[{idx}]", seen, depth + 1)
                for idx, item in enumerate(value)
            ]
        finally:
            seen.remove(obj_id)

    raise UnsupportedTypeError(value, path)
