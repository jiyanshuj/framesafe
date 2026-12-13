"""Tests for NaN, NaT, pd.NA, and positive/negative infinity policies."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from framesafe import MissingValueError, NonFiniteValueError, dumps, serialize


def test_missing_values_convert_to_none() -> None:
    df = pd.DataFrame(
        {
            "i": pd.Series([1, pd.NA], dtype="Int64"),
            "f": pd.Series([1.5, np.nan], dtype="Float64"),
            "b": pd.Series([True, pd.NA], dtype="boolean"),
            "s": pd.Series(["alpha", pd.NA], dtype="string"),
            "ts": pd.Series([pd.Timestamp("2026-01-01T00:00:00Z"), pd.NaT]),
        }
    )

    assert serialize(df) == [
        {
            "i": 1,
            "f": 1.5,
            "b": True,
            "s": "alpha",
            "ts": "2026-01-01T00:00:00+00:00",
        },
        {
            "i": None,
            "f": None,
            "b": None,
            "s": None,
            "ts": None,
        },
    ]
    assert json.loads(dumps(df)) == serialize(df)


def test_sparse_and_nullable_uint64() -> None:
    df = pd.DataFrame(
        {
            "u64": pd.Series([18_446_744_073_709_551_615, pd.NA], dtype="UInt64"),
            "sp": pd.Series(pd.arrays.SparseArray([0.0, np.nan])),
        }
    )
    assert serialize(df) == [
        {"u64": 18_446_744_073_709_551_615, "sp": 0.0},
        {"u64": None, "sp": None},
    ]


def test_nan_mode_error_raises_on_nan_nat_and_pd_na() -> None:
    with pytest.raises(MissingValueError, match=r"\$\['x'\].*nan_mode='error'"):
        serialize({"x": float("nan")}, nan_mode="error")

    with pytest.raises(MissingValueError, match=r"\$\[1\]\['a'\]"):
        serialize(pd.DataFrame({"a": [1, pd.NA]}, dtype="Int64"), nan_mode="error")

    with pytest.raises(MissingValueError, match=r"\$\['t'\]"):
        serialize({"t": pd.NaT}, nan_mode="error")


@pytest.mark.parametrize(
    ("inf_mode", "expected"),
    [
        ("null", {"pos": None, "neg": None}),
        ("string", {"pos": "Infinity", "neg": "-Infinity"}),
    ],
)
def test_infinity_modes_non_raising(inf_mode: str, expected: dict[str, object]) -> None:
    payload = {"pos": np.float64(np.inf), "neg": float("-inf")}
    result = serialize(payload, inf_mode=inf_mode)  # type: ignore[arg-type]
    assert result == expected
    assert json.loads(dumps(payload, inf_mode=inf_mode)) == expected  # type: ignore[arg-type]


def test_infinity_error_mode() -> None:
    with pytest.raises(NonFiniteValueError, match=r"'-inf'.*\$\['neg'\]") as exc_info:
        serialize({"ok": 1.0, "neg": np.float64(-np.inf)}, inf_mode="error")
    assert exc_info.value.path == "$['neg']"

    df = pd.DataFrame({"x": [1.0, np.inf, -np.inf]})
    with pytest.raises(NonFiniteValueError, match=r"\$\[1\]\['x'\]"):
        serialize(df, inf_mode="error")

    with pytest.raises(NonFiniteValueError, match=r"inf_mode='error'"):
        dumps(float("inf"), inf_mode="error")
