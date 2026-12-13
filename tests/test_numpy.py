"""Tests for NumPy scalars and N-dimensional arrays."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import framesafe.converters as converters
from framesafe import (
    ExtendedPrecisionFloatError,
    FrameSafeError,
    MaxDepthExceededError,
    NonFiniteValueError,
    UnsupportedTypeError,
    dumps,
    serialize,
)


def test_numpy_integers_preserve_precision() -> None:
    payload = {
        "i8": np.int8(-8),
        "i16": np.int16(-16),
        "i32": np.int32(32),
        "i64": np.int64(9_007_199_254_740_993),  # > 2**53
        "u8": np.uint8(255),
        "u64": np.uint64(18_446_744_073_709_551_615),
    }
    result = serialize(payload)
    assert result == {
        "i8": -8,
        "i16": -16,
        "i32": 32,
        "i64": 9_007_199_254_740_993,
        "u8": 255,
        "u64": 18_446_744_073_709_551_615,
    }
    for val in result.values():
        assert type(val) is int


def test_numpy_booleans_and_strings() -> None:
    result = serialize({"flag": np.bool_(True), "label": np.str_("ok")})
    assert result == {"flag": True, "label": "ok"}
    assert type(result["flag"]) is bool
    assert type(result["label"]) is str


def test_numpy_floats() -> None:
    result = serialize(
        {
            "f16": np.float16(1.5),
            "f32": np.float32(2.25),
            "f64": np.float64(3.141592653589793),
        }
    )
    assert type(result["f16"]) is float
    assert type(result["f32"]) is float
    assert result["f64"] == 3.141592653589793


def test_numpy_arrays_various_dimensions_and_dtypes() -> None:
    arr_0d = np.array(42, dtype=np.int64)
    arr_0d_nan = np.array(np.nan)
    arr_0d_dt = np.array(np.datetime64("2026-01-15T08:30:00"))
    arr_0d_nat = np.array(np.datetime64("NaT"))
    arr_2d_int = np.array([[1, 2], [3, 4]], dtype=np.int32)
    arr_2d_float_nan = np.array([[1.0, np.nan], [np.inf, -np.inf]], dtype=np.float64)
    arr_empty = np.array([], dtype=np.float64)
    arr_obj = np.array(
        [pd.Timestamp("2026-01-01"), pd.NA, {"x": np.int64(7)}], dtype=object
    )

    assert serialize(arr_0d) == 42
    assert type(serialize(arr_0d)) is int
    assert serialize(arr_0d_nan) is None
    assert serialize(arr_0d_dt) == "2026-01-15T08:30:00"
    assert serialize(arr_0d_nat) is None
    assert serialize(arr_2d_int) == [[1, 2], [3, 4]]
    assert serialize(arr_2d_float_nan) == [[1.0, None], [None, None]]
    assert serialize(arr_empty) == []
    assert serialize(arr_obj) == ["2026-01-01T00:00:00", None, {"x": 7}]

    with pytest.raises(NonFiniteValueError, match=r"\$\[1\]\[0\]"):
        serialize(arr_2d_float_nan, inf_mode="error")


def test_unsupported_numpy_complex_array_raises() -> None:
    arr = np.array([1 + 2j], dtype=np.complex128)
    with pytest.raises(UnsupportedTypeError, match=r"\$\[0\]"):
        serialize(arr)


def test_circular_references_in_0d_and_nd_numpy_object_arrays() -> None:
    arr0 = np.empty((), dtype=object)
    arr0[()] = arr0
    with pytest.raises(FrameSafeError, match="Circular reference detected"):
        serialize(arr0)

    arr1 = np.empty(1, dtype=object)
    arr1[0] = arr1
    with pytest.raises(FrameSafeError, match="Circular reference detected"):
        serialize(arr1)

    nested_0d = np.empty((), dtype=object)
    nested_0d[()] = {"inner": [1, 2]}
    with pytest.raises(MaxDepthExceededError):
        serialize(nested_0d, max_depth=2)


def test_extended_precision_float_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    # Simulate an >52-bit mantissa platform (e.g., Linux 80-bit longdouble)
    monkeypatch.setattr(converters, "_is_extended_precision_dtype", lambda _dt: True)

    class _ImpreciseLongDouble(np.float64):
        def __new__(cls, val: float) -> _ImpreciseLongDouble:
            return super().__new__(cls, val)

        def __ne__(self, other: object) -> bool:
            return True

    # Test precision-loss path when type(value)(float(value)) != value
    with pytest.raises(ExtendedPrecisionFloatError, match=r"\$\['x'\]"):
        serialize({"x": _ImpreciseLongDouble(1.0)})

    # Overflow to inf when converted to Python float64
    class _OverflowLongDouble(np.float64):
        def __new__(cls, val: float) -> _OverflowLongDouble:
            return super().__new__(cls, val)

        def __float__(self) -> float:
            return float("inf")

    with pytest.raises(ExtendedPrecisionFloatError, match=r"\$\['y'\]"):
        serialize({"y": _OverflowLongDouble(1.0)})


def test_float32_and_float16_shortest_round_trip_and_widen_mode() -> None:
    arr32 = np.array([0.1, 0.2, 0.3], dtype=np.float32)
    assert dumps({"p": arr32}) == '{"p": [0.1, 0.2, 0.3]}'

    # Widening mode preserves old float64-widened behavior
    widened = serialize({"p": arr32}, float32_mode="widen")
    assert widened["p"][0] == float(np.float32(0.1))
    assert widened["p"][0] != 0.1

    # Scalar, 2D array, DataFrame float32/float16/Float32, and Series round-trip
    df = pd.DataFrame(
        {
            "f32": pd.Series([0.1, 0.2, np.nan], dtype="float32"),
            "f16": pd.Series([0.1, 0.3, np.nan], dtype="float16"),
            "ea32": pd.Series([0.1, pd.NA, 0.3], dtype="Float32"),
        }
    )
    df_records = serialize(df)
    assert df_records[0] == {"f32": 0.1, "f16": 0.1, "ea32": 0.1}
    assert df_records[1] == {"f32": 0.2, "f16": 0.3, "ea32": None}
    assert df_records[2]["f32"] is None and df_records[2]["f16"] is None
    assert np.float32(df_records[2]["ea32"]) == np.float32(0.3)

    s = pd.Series([0.1, 0.2], dtype="float32")
    assert serialize(s) == [0.1, 0.2]

    with pytest.raises(ValueError, match="Invalid float32_mode"):
        serialize(1.0, float32_mode="invalid")  # type: ignore[arg-type]
