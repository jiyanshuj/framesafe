"""Property-based tests using Hypothesis."""

from __future__ import annotations

import datetime
import json
import math

import numpy as np
import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

from framesafe import (
    FrameSafeError,
    SerializationPolicy,
    dumps,
    inspect,
    serialize,
    serialize_with_report,
)

_SCALAR_VALUES = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(min_value=-(2**62), max_value=2**62),
    st.floats(allow_nan=True, allow_infinity=True),
    st.text(max_size=20),
    st.datetimes(
        min_value=datetime.datetime(1970, 1, 1),
        max_value=datetime.datetime(2100, 1, 1),
        timezones=st.just(datetime.timezone.utc),
    ),
)

_NESTED_VALUES = st.recursive(
    _SCALAR_VALUES,
    lambda children: st.one_of(
        st.lists(children, max_size=6),
        st.dictionaries(st.text(min_size=1, max_size=8), children, max_size=6),
    ),
    max_leaves=25,
)


@given(st.floats(allow_nan=False, allow_infinity=False, width=32))
@settings(max_examples=100, deadline=None)
def test_float32_shortest_round_trips_exactly(val: float) -> None:
    f32 = np.float32(val)
    encoded = dumps(f32)
    decoded = np.float32(json.loads(encoded))
    assert decoded == f32


@given(_NESTED_VALUES)
@settings(max_examples=75, deadline=None)
def test_dumps_always_produces_strict_rfc_json(payload: object) -> None:
    raw = dumps(payload)
    assert "NaN" not in raw or '"NaN"' in raw
    parsed = json.loads(raw)
    # Re-serializing parsed output with allow_nan=False must always succeed.
    json.dumps(parsed, allow_nan=False)


@given(
    st.datetimes(
        min_value=datetime.datetime(1970, 1, 1),
        max_value=datetime.datetime(2100, 1, 1),
        timezones=st.just(datetime.timezone.utc),
    )
)
def test_datetime_and_timestamp_epoch_ms_always_agree(dt: datetime.datetime) -> None:
    ts = pd.Timestamp(dt)
    assert serialize(dt, datetime_mode="epoch_ms") == serialize(
        ts, datetime_mode="epoch_ms"
    )


@given(
    st.lists(
        st.floats(allow_nan=True, allow_infinity=True, width=64),
        min_size=0,
        max_size=25,
    )
)
def test_numpy_float_array_conversion_has_no_non_finite_values(
    values: list[float],
) -> None:
    arr = np.array(values, dtype=np.float64)
    arr_copy = arr.copy()
    result = serialize(arr)
    assert np.array_equal(arr, arr_copy, equal_nan=True)
    assert all(
        item is None or (isinstance(item, float) and math.isfinite(item))
        for item in result
    )


@given(
    _NESTED_VALUES,
    st.sampled_from(["null", "error", "string"]),
    st.sampled_from(["null", "error"]),
    st.sampled_from(["allow", "error", "stringify"]),
)
@settings(max_examples=60, deadline=None)
def test_inspect_and_serialize_engine_never_disagree(
    payload: object,
    inf_mode: str,
    nan_mode: str,
    js_safe_integers: str,
) -> None:
    policy = SerializationPolicy(
        inf_mode=inf_mode,  # type: ignore[arg-type]
        nan_mode=nan_mode,  # type: ignore[arg-type]
        js_safe_integers=js_safe_integers,  # type: ignore[arg-type]
    )
    report = inspect(payload, policy=policy)
    if report.is_serializable:
        result = serialize_with_report(payload, policy=policy)
        assert result.data == serialize(payload, policy=policy)
        assert result.report == report
    else:
        try:
            serialize(payload, policy=policy)
        except FrameSafeError:
            pass
        else:
            raise AssertionError("inspect() reported error but serialize() succeeded")
