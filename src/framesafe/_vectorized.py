"""Vectorized column-level converters and diagnostics for Pandas DataFrames."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from .config import JS_MAX_SAFE_INTEGER
from .exceptions import (
    MissingValueError,
    NonFiniteValueError,
    UnsafeIntegerError,
)

if TYPE_CHECKING:
    from .converters import _TraversalState

_HANDLED_BY_VECTOR = object()
_FALLBACK_TO_SLOW = object()


def _sample_rows(mask: np.ndarray[Any, np.dtype[np.bool_]]) -> tuple[int, ...]:
    idx = np.flatnonzero(mask)[:5]
    return tuple(int(i) for i in idx)


def _first_true(mask: np.ndarray[Any, np.dtype[np.bool_]]) -> int:
    return int(np.flatnonzero(mask)[0])


def _emit_missing_vectorized(
    state: _TraversalState,
    mask: np.ndarray[Any, np.dtype[np.bool_]],
    path: str,
    key_suffix: str,
    col_label: str,
    col_dtype: str,
    *,
    kind: str,
    raw_sentinel: object,
) -> int:
    """Record vectorized missing-value diagnostics; return first offending index."""
    first_idx = _first_true(mask)
    count = int(mask.sum())
    collector = state.collector
    if collector is not None:
        severity = "error" if state.policy.nan_mode == "error" else "warning"
        if severity == "warning":
            if kind == "nat":
                collector.nat_to_null += count
            elif kind == "na":
                collector.na_to_null += count
            else:
                collector.nan_to_null += count
        collector.add_issue(
            code="FS002",
            severity=severity,  # type: ignore[arg-type]
            title="Missing values",
            message=(
                "Missing values (NaN/NaT/pd.NA) detected"
                + (
                    " and converted to null."
                    if severity == "warning"
                    else " with nan_mode='error'."
                )
            ),
            path=f"{path}[{first_idx}]{key_suffix}",
            suggestion=(
                "Fill or drop missing values before serialization, "
                "or keep nan_mode='null'."
            ),
            count=count,
            column=col_label,
            row=first_idx,
            dtype=col_dtype,
            raw_value=raw_sentinel,
            has_raw_value=True,
            group_key=col_label,
        )
        # Populate up to 5 sample rows matching slow-path behavior.
        if count > 1:
            for r in _sample_rows(mask)[1:]:
                collector.add_issue(
                    code="FS002",
                    severity=severity,  # type: ignore[arg-type]
                    title="Missing values",
                    message="",
                    path=f"{path}[{first_idx}]{key_suffix}",
                    suggestion="",
                    count=0,
                    column=col_label,
                    row=r,
                    dtype=col_dtype,
                    group_key=col_label,
                )
    return first_idx


def _emit_inf_vectorized(
    state: _TraversalState,
    inf_mask: np.ndarray[Any, np.dtype[np.bool_]],
    np_arr: np.ndarray[Any, Any],
    path: str,
    key_suffix: str,
    col_label: str,
    col_dtype: str,
) -> int:
    first_idx = _first_true(inf_mask)
    count = int(inf_mask.sum())
    mode = state.policy.inf_mode
    collector = state.collector
    if collector is not None:
        severity = "error" if mode == "error" else "warning"
        if mode == "null":
            collector.inf_to_null += count
            detail = "Non-finite floats (+/-inf) converted to null."
        elif mode == "string":
            collector.inf_to_string += count
            detail = "Non-finite floats (+/-inf) converted to string literals."
        else:
            detail = "Non-finite floats (+/-inf) rejected by inf_mode='error'."
        collector.add_issue(
            code="FS005",
            severity=severity,  # type: ignore[arg-type]
            title="Non-finite floats",
            message=detail,
            path=f"{path}[{first_idx}]{key_suffix}",
            suggestion=(
                "Replace +/-inf values at the source or configure inf_mode='null'."
            ),
            count=count,
            column=col_label,
            row=first_idx,
            dtype=col_dtype,
            raw_value=float(np_arr[first_idx]),
            has_raw_value=True,
            group_key=col_label,
        )
        if count > 1:
            for r in _sample_rows(inf_mask)[1:]:
                collector.add_issue(
                    code="FS005",
                    severity=severity,  # type: ignore[arg-type]
                    title="Non-finite floats",
                    message="",
                    path=f"{path}[{first_idx}]{key_suffix}",
                    suggestion="",
                    count=0,
                    column=col_label,
                    row=r,
                    dtype=col_dtype,
                    group_key=col_label,
                )
    return first_idx


def _emit_unsafe_int_vectorized(
    state: _TraversalState,
    unsafe_mask: np.ndarray[Any, np.dtype[np.bool_]],
    np_arr: np.ndarray[Any, Any],
    path: str,
    key_suffix: str,
    col_label: str,
    col_dtype: str,
) -> int:
    first_idx = _first_true(unsafe_mask)
    count = int(unsafe_mask.sum())
    mode = state.policy.js_safe_integers
    collector = state.collector
    if collector is not None:
        if mode == "error":
            severity = "error"
            collector.integers_unsafe_for_js += count
            msg = (
                "Integer exceeds JavaScript Number.MAX_SAFE_INTEGER "
                "with js_safe_integers='error'."
            )
        elif mode == "stringify":
            severity = "info"
            collector.integers_stringified_for_js += count
            msg = "Integer outside JavaScript safe range converted to string."
        else:
            severity = "warning"
            collector.integers_unsafe_for_js += count
            msg = (
                "Integer exceeds JavaScript safe range [-(2**53-1), 2**53-1] "
                "and may lose precision in browser clients."
            )
        collector.add_issue(
            code="FS003",
            severity=severity,  # type: ignore[arg-type]
            title="Integer precision risk",
            message=msg,
            path=f"{path}[{first_idx}]{key_suffix}",
            suggestion=(
                "Cast 64-bit IDs to strings or set "
                "js_safe_integers='stringify' for browser consumers."
            ),
            count=count,
            column=col_label,
            row=first_idx,
            dtype=col_dtype,
            raw_value=int(np_arr[first_idx]),
            has_raw_value=True,
            group_key=col_label,
        )
        if count > 1:
            for r in _sample_rows(unsafe_mask)[1:]:
                collector.add_issue(
                    code="FS003",
                    severity=severity,  # type: ignore[arg-type]
                    title="Integer precision risk",
                    message="",
                    path=f"{path}[{first_idx}]{key_suffix}",
                    suggestion="",
                    count=0,
                    column=col_label,
                    row=r,
                    dtype=col_dtype,
                    group_key=col_label,
                )
    return first_idx


def _emit_temporal_vectorized(
    state: _TraversalState,
    valid_mask: np.ndarray[Any, np.dtype[np.bool_]],
    path: str,
    key_suffix: str,
    col_label: str,
    col_dtype: str,
    *,
    kind: str,
) -> None:
    collector = state.collector
    if collector is None:
        return
    count = int(valid_mask.sum())
    if count == 0:
        return
    first_idx = _first_true(valid_mask)
    if kind == "timestamp":
        collector.timestamps_converted += count
        msg = (
            "Datetime/Timestamp values formatted using "
            f"datetime_mode={state.policy.datetime_mode!r}."
        )
    else:
        collector.timedeltas_converted += count
        msg = "Timedelta values serialized as ISO 8601 duration strings."
    collector.add_issue(
        code="FS006",
        severity="info",
        title="Temporal conversion",
        message=msg,
        path=f"{path}[{first_idx}]{key_suffix}",
        suggestion="Ensure API consumers expect this temporal format.",
        count=count,
        column=col_label,
        row=first_idx,
        dtype=col_dtype,
        group_key=col_label,
    )
    if count > 1:
        for r in _sample_rows(valid_mask)[1:]:
            collector.add_issue(
                code="FS006",
                severity="info",
                title="Temporal conversion",
                message="",
                path=f"{path}[{first_idx}]{key_suffix}",
                suggestion="",
                count=0,
                column=col_label,
                row=r,
                dtype=col_dtype,
                group_key=col_label,
            )


def _emit_fs011_vectorized(
    state: _TraversalState,
    finite_mask: np.ndarray[Any, np.dtype[np.bool_]],
    np_arr: np.ndarray[Any, Any],
    path: str,
    key_suffix: str,
    col_label: str,
    col_dtype: str,
) -> None:
    collector = state.collector
    if collector is None:
        return
    count = int(finite_mask.sum())
    if count == 0:
        return
    first_idx = _first_true(finite_mask)
    type_name = type(np_arr[first_idx]).__name__
    collector.add_issue(
        code="FS011",
        severity="warning",
        title="Narrow float widened",
        message=f"{type_name} values widened to float64 representation.",
        path=f"{path}[{first_idx}]{key_suffix}",
        suggestion=(
            "Use float32_mode='shortest' (default) to emit shortest "
            "round-trip decimals."
        ),
        count=count,
        column=col_label,
        row=first_idx,
        dtype=col_dtype,
        raw_value=np_arr[first_idx],
        has_raw_value=True,
        group_key=col_label,
    )
    if count > 1:
        for r in _sample_rows(finite_mask)[1:]:
            collector.add_issue(
                code="FS011",
                severity="warning",
                title="Narrow float widened",
                message="",
                path=f"{path}[{first_idx}]{key_suffix}",
                suggestion="",
                count=0,
                column=col_label,
                row=r,
                dtype=col_dtype,
                group_key=col_label,
            )


def _unsafe_int_mask(
    np_arr: np.ndarray[Any, Any],
) -> np.ndarray[Any, np.dtype[np.bool_]]:
    if np_arr.dtype.kind == "u":
        return np_arr > JS_MAX_SAFE_INTEGER
    return (np_arr > JS_MAX_SAFE_INTEGER) | (np_arr < -JS_MAX_SAFE_INTEGER)


def _convert_float_array(
    np_arr: np.ndarray[Any, Any],
    na_mask: np.ndarray[Any, np.dtype[np.bool_]] | None,
    state: _TraversalState,
    path: str,
    key_suffix: str,
    col_label: str,
    col_dtype: str,
) -> list[Any] | None:
    policy = state.policy
    first_na = _first_true(na_mask) if (na_mask is not None and na_mask.any()) else None
    valid_mask = ~na_mask if na_mask is not None else np.ones(len(np_arr), dtype=bool)
    nan_mask = np.isnan(np_arr) & valid_mask
    inf_mask = np.isinf(np_arr) & valid_mask
    finite_mask = np.isfinite(np_arr) & valid_mask

    first_nan = _first_true(nan_mask) if nan_mask.any() else None
    first_inf = _first_true(inf_mask) if inf_mask.any() else None
    is_narrow = np_arr.dtype in (np.float32, np.float16)
    first_narrow = (
        _first_true(finite_mask)
        if (is_narrow and policy.float32_mode == "widen" and finite_mask.any())
        else None
    )

    # Emit diagnostics in first-seen row order to match row-by-row traversal.
    events: list[tuple[int, Any]] = []
    if first_na is not None and na_mask is not None:
        events.append(
            (
                first_na,
                lambda: _emit_missing_vectorized(
                    state,
                    na_mask,
                    path,
                    key_suffix,
                    col_label,
                    col_dtype,
                    kind="na",
                    raw_sentinel=pd.NA,
                ),
            )
        )
    if first_nan is not None:
        events.append(
            (
                first_nan,
                lambda: _emit_missing_vectorized(
                    state,
                    nan_mask,
                    path,
                    key_suffix,
                    col_label,
                    col_dtype,
                    kind="nan",
                    raw_sentinel=float("nan"),
                ),
            )
        )
    if first_inf is not None:
        events.append(
            (
                first_inf,
                lambda: _emit_inf_vectorized(
                    state, inf_mask, np_arr, path, key_suffix, col_label, col_dtype
                ),
            )
        )
    if first_narrow is not None:
        events.append(
            (
                first_narrow,
                lambda: _emit_fs011_vectorized(
                    state, finite_mask, np_arr, path, key_suffix, col_label, col_dtype
                ),
            )
        )
    events.sort(key=lambda item: item[0])
    for _, emit in events:
        emit()

    if state.raise_on_error:
        err_candidates: list[tuple[int, Exception]] = []
        if policy.nan_mode == "error":
            if first_na is not None:
                err_candidates.append(
                    (
                        first_na,
                        MissingValueError(pd.NA, f"{path}[{first_na}]{key_suffix}"),
                    )
                )
            if first_nan is not None:
                err_candidates.append(
                    (
                        first_nan,
                        MissingValueError(
                            float("nan"), f"{path}[{first_nan}]{key_suffix}"
                        ),
                    )
                )
        if policy.inf_mode == "error" and first_inf is not None:
            err_candidates.append(
                (
                    first_inf,
                    NonFiniteValueError(
                        float(np_arr[first_inf]), f"{path}[{first_inf}]{key_suffix}"
                    ),
                )
            )
        if err_candidates:
            err_candidates.sort(key=lambda item: item[0])
            raise err_candidates[0][1]

    if not state.build_output:
        return None

    if is_narrow and policy.float32_mode == "shortest":
        str_vals = np_arr.astype(str).tolist()
        if finite_mask.all():
            return list(map(float, str_vals))
        if policy.inf_mode == "string" and inf_mask.any():
            return [
                ("-Infinity" if val < 0 else "Infinity")
                if is_inf
                else (float(s) if is_fin else None)
                for val, s, is_fin, is_inf in zip(
                    np_arr.tolist(),
                    str_vals,
                    finite_mask.tolist(),
                    inf_mask.tolist(),
                    strict=True,
                )
            ]
        return [
            float(s) if is_fin else None
            for s, is_fin in zip(str_vals, finite_mask.tolist(), strict=True)
        ]

    py_vals = np_arr.tolist()
    if finite_mask.all():
        return py_vals
    if policy.inf_mode == "string" and inf_mask.any():
        return [
            ("-Infinity" if v < 0 else "Infinity")
            if is_inf
            else (v if is_fin else None)
            for v, is_fin, is_inf in zip(
                py_vals, finite_mask.tolist(), inf_mask.tolist(), strict=True
            )
        ]
    return [
        v if is_fin else None
        for v, is_fin in zip(py_vals, finite_mask.tolist(), strict=True)
    ]


def convert_series_vectorized(
    series: pd.Series[Any],
    state: _TraversalState,
    path: str,
    col_key: Any,
    col_label: str,
    *,
    col_suffix: str | None = None,
) -> Any:
    """Vectorize a DataFrame column; return _FALLBACK_TO_SLOW if unsupported."""
    key_suffix = col_suffix if col_suffix is not None else f"[{col_key!r}]"
    dtype = series.dtype
    col_dtype = str(dtype)
    policy = state.policy

    # Fall back for Arrow, Sparse, Period, Interval, or object columns.
    if isinstance(dtype, (pd.SparseDtype, pd.PeriodDtype, pd.IntervalDtype)):
        return _FALLBACK_TO_SLOW
    if hasattr(pd, "ArrowDtype") and isinstance(dtype, pd.ArrowDtype):
        return _FALLBACK_TO_SLOW
    if dtype == np.dtype(object):
        inferred = pd.api.types.infer_dtype(series, skipna=False)
        if inferred == "string":
            return list(map(str, series.tolist())) if state.build_output else None
        if inferred == "boolean":
            return [bool(v) for v in series.tolist()] if state.build_output else None
        return _FALLBACK_TO_SLOW

    is_numpy_dtype = isinstance(dtype, np.dtype)

    # Plain NumPy bool
    if is_numpy_dtype and dtype == np.dtype(bool):
        return series.to_numpy(copy=False).tolist() if state.build_output else None

    # Nullable BooleanDtype
    if isinstance(dtype, pd.BooleanDtype):
        arr = series.array
        mask = arr._mask
        if mask.any():
            first_na = _emit_missing_vectorized(
                state,
                mask,
                path,
                key_suffix,
                col_label,
                col_dtype,
                kind="na",
                raw_sentinel=pd.NA,
            )
            if policy.nan_mode == "error" and state.raise_on_error:
                raise MissingValueError(pd.NA, f"{path}[{first_na}]{key_suffix}")
            if not state.build_output:
                return None
            return [
                None if m else v
                for v, m in zip(arr._data.tolist(), mask.tolist(), strict=True)
            ]
        return arr._data.tolist() if state.build_output else None

    # Plain NumPy signed/unsigned integers
    if is_numpy_dtype and dtype.kind in ("i", "u"):
        np_arr = series.to_numpy(copy=False)
        if policy.js_safe_integers != "allow" or state.collector is not None:
            unsafe_mask = _unsafe_int_mask(np_arr)
            if unsafe_mask.any():
                first_idx = _emit_unsafe_int_vectorized(
                    state, unsafe_mask, np_arr, path, key_suffix, col_label, col_dtype
                )
                if policy.js_safe_integers == "error" and state.raise_on_error:
                    raise UnsafeIntegerError(f"{path}[{first_idx}]{key_suffix}")
                if not state.build_output:
                    return None
                py_vals = np_arr.tolist()
                if policy.js_safe_integers == "stringify":
                    return [
                        str(v) if u else v
                        for v, u in zip(py_vals, unsafe_mask.tolist(), strict=True)
                    ]
                return py_vals
        return np_arr.tolist() if state.build_output else None

    # Nullable Int8-UInt64
    if pd.api.types.is_integer_dtype(dtype) and hasattr(series.array, "_mask"):
        arr = series.array
        mask = arr._mask
        data = arr._data
        first_na: int | None = _first_true(mask) if mask.any() else None
        unsafe_mask = (
            _unsafe_int_mask(data) & ~mask
            if (policy.js_safe_integers != "allow" or state.collector is not None)
            else None
        )
        first_unsafe: int | None = (
            _first_true(unsafe_mask)
            if (unsafe_mask is not None and unsafe_mask.any())
            else None
        )
        int_events: list[tuple[int, Any]] = []
        if first_na is not None:
            int_events.append(
                (
                    first_na,
                    lambda: _emit_missing_vectorized(
                        state,
                        mask,
                        path,
                        key_suffix,
                        col_label,
                        col_dtype,
                        kind="na",
                        raw_sentinel=pd.NA,
                    ),
                )
            )
        if first_unsafe is not None and unsafe_mask is not None:
            int_events.append(
                (
                    first_unsafe,
                    lambda: _emit_unsafe_int_vectorized(
                        state, unsafe_mask, data, path, key_suffix, col_label, col_dtype
                    ),
                )
            )
        int_events.sort(key=lambda item: item[0])
        for _, emit in int_events:
            emit()
        if state.raise_on_error:
            err_candidates: list[tuple[int, Exception]] = []
            if policy.nan_mode == "error" and first_na is not None:
                err_candidates.append(
                    (
                        first_na,
                        MissingValueError(pd.NA, f"{path}[{first_na}]{key_suffix}"),
                    )
                )
            if policy.js_safe_integers == "error" and first_unsafe is not None:
                err_candidates.append(
                    (
                        first_unsafe,
                        UnsafeIntegerError(f"{path}[{first_unsafe}]{key_suffix}"),
                    )
                )
            if err_candidates:
                err_candidates.sort(key=lambda item: item[0])
                raise err_candidates[0][1]
        if not state.build_output:
            return None
        py_vals = data.tolist()
        if not mask.any():
            if (
                unsafe_mask is not None
                and unsafe_mask.any()
                and policy.js_safe_integers == "stringify"
            ):
                return [
                    str(v) if u else v
                    for v, u in zip(py_vals, unsafe_mask.tolist(), strict=True)
                ]
            return py_vals
        if (
            unsafe_mask is not None
            and unsafe_mask.any()
            and policy.js_safe_integers == "stringify"
        ):
            return [
                None if m else (str(v) if u else v)
                for v, m, u in zip(
                    py_vals, mask.tolist(), unsafe_mask.tolist(), strict=True
                )
            ]
        return [None if m else v for v, m in zip(py_vals, mask.tolist(), strict=True)]

    # Plain NumPy floats (float16, float32, float64; skip extended precision >52 bits)
    if is_numpy_dtype and dtype.kind == "f" and int(np.finfo(dtype).nmant) <= 52:
        return _convert_float_array(
            series.to_numpy(copy=False),
            None,
            state,
            path,
            key_suffix,
            col_label,
            col_dtype,
        )

    # Nullable Float32 / Float64
    if isinstance(dtype, (pd.Float32Dtype, pd.Float64Dtype)):
        arr = series.array
        return _convert_float_array(
            arr._data, arr._mask, state, path, key_suffix, col_label, col_dtype
        )

    # StringDtype (python / standard storage)
    if isinstance(dtype, pd.StringDtype) and dtype.storage != "pyarrow":
        na_mask = series.isna().to_numpy()
        if na_mask.any():
            first_na = _emit_missing_vectorized(
                state,
                na_mask,
                path,
                key_suffix,
                col_label,
                col_dtype,
                kind="na",
                raw_sentinel=pd.NA,
            )
            if policy.nan_mode == "error" and state.raise_on_error:
                raise MissingValueError(pd.NA, f"{path}[{first_na}]{key_suffix}")
            if not state.build_output:
                return None
            return [
                None if m else v
                for v, m in zip(series.tolist(), na_mask.tolist(), strict=True)
            ]
        return series.tolist() if state.build_output else None

    # Datetime64 (naive and tz-aware)
    if isinstance(dtype, pd.DatetimeTZDtype) or dtype.kind == "M":
        nat_mask = series.isna().to_numpy()
        has_nat = bool(nat_mask.any())
        valid_mask = ~nat_mask
        has_valid = bool(valid_mask.any())
        first_nat = _first_true(nat_mask) if has_nat else None
        first_valid = _first_true(valid_mask) if has_valid else None

        if first_valid is not None and (first_nat is None or first_valid < first_nat):
            _emit_temporal_vectorized(
                state,
                valid_mask,
                path,
                key_suffix,
                col_label,
                col_dtype,
                kind="timestamp",
            )
        if first_nat is not None:
            _emit_missing_vectorized(
                state,
                nat_mask,
                path,
                key_suffix,
                col_label,
                col_dtype,
                kind="nat",
                raw_sentinel=pd.NaT,
            )
            if policy.nan_mode == "error" and state.raise_on_error:
                raise MissingValueError(pd.NaT, f"{path}[{first_nat}]{key_suffix}")
        if (
            first_valid is not None
            and first_nat is not None
            and first_nat < first_valid
        ):
            _emit_temporal_vectorized(
                state,
                valid_mask,
                path,
                key_suffix,
                col_label,
                col_dtype,
                kind="timestamp",
            )
        if not state.build_output:
            return None
        if policy.datetime_mode == "epoch_ms":
            ms_vals = series.dt.as_unit("ms").array._ndarray.view("i8").tolist()
            if not has_nat:
                return ms_vals
            return [
                None if m else v
                for v, m in zip(ms_vals, nat_mask.tolist(), strict=True)
            ]
        tz = getattr(dtype, "tz", None)
        is_utc = tz is not None and str(tz) == "UTC"
        if tz is None or is_utc:
            arr_raw = (
                series.dt.tz_localize(None).to_numpy(copy=False)
                if is_utc
                else series.to_numpy(copy=False)
            )
            valid_raw = arr_raw[~nat_mask] if has_nat else arr_raw
            if len(valid_raw) > 0 and np.array_equal(
                valid_raw, valid_raw.astype("datetime64[s]")
            ):
                iso_strs = np.datetime_as_string(arr_raw, unit="s").tolist()
                if not has_nat:
                    return [f"{s}+00:00" for s in iso_strs] if is_utc else iso_strs
                return [
                    None if m else (f"{s}+00:00" if is_utc else s)
                    for s, m in zip(iso_strs, nat_mask.tolist(), strict=True)
                ]
        ts_vals = series.tolist()
        if not has_nat:
            return [ts.isoformat() for ts in ts_vals]
        return [
            None if m else ts.isoformat()
            for ts, m in zip(ts_vals, nat_mask.tolist(), strict=True)
        ]

    # Timedelta64
    if dtype.kind == "m":
        nat_mask = series.isna().to_numpy()
        has_nat = bool(nat_mask.any())
        valid_mask = ~nat_mask
        has_valid = bool(valid_mask.any())
        first_nat = _first_true(nat_mask) if has_nat else None
        first_valid = _first_true(valid_mask) if has_valid else None

        if first_valid is not None and (first_nat is None or first_valid < first_nat):
            _emit_temporal_vectorized(
                state,
                valid_mask,
                path,
                key_suffix,
                col_label,
                col_dtype,
                kind="timedelta",
            )
        if first_nat is not None:
            _emit_missing_vectorized(
                state,
                nat_mask,
                path,
                key_suffix,
                col_label,
                col_dtype,
                kind="nat",
                raw_sentinel=pd.NaT,
            )
            if policy.nan_mode == "error" and state.raise_on_error:
                raise MissingValueError(pd.NaT, f"{path}[{first_nat}]{key_suffix}")
        if (
            first_valid is not None
            and first_nat is not None
            and first_nat < first_valid
        ):
            _emit_temporal_vectorized(
                state,
                valid_mask,
                path,
                key_suffix,
                col_label,
                col_dtype,
                kind="timedelta",
            )
        if not state.build_output:
            return None
        td_vals = series.tolist()
        if not has_nat:
            return [td.isoformat() for td in td_vals]
        return [
            None if m else td.isoformat()
            for td, m in zip(td_vals, nat_mask.tolist(), strict=True)
        ]

    # Categorical with plain string categories (safe without per-row diagnostics)
    if isinstance(dtype, pd.CategoricalDtype):
        cat = series.cat
        cat_dtype = cat.categories.dtype
        if isinstance(cat_dtype, pd.StringDtype) or cat_dtype == np.dtype(object):
            # Verify all category labels are plain strings.
            cats_list = cat.categories.tolist()
            if all(type(c) is str for c in cats_list):
                codes = cat.codes.to_numpy(copy=False)
                na_mask = codes == -1
                if na_mask.any():
                    first_na = _emit_missing_vectorized(
                        state,
                        na_mask,
                        path,
                        key_suffix,
                        col_label,
                        col_dtype,
                        kind="nan",
                        raw_sentinel=float("nan"),
                    )
                    if policy.nan_mode == "error" and state.raise_on_error:
                        raise MissingValueError(
                            float("nan"), f"{path}[{first_na}]{key_suffix}"
                        )
                if not state.build_output:
                    return None
                if not na_mask.any():
                    return [cats_list[c] for c in codes.tolist()]
                return [None if c == -1 else cats_list[c] for c in codes.tolist()]

    return _FALLBACK_TO_SLOW
