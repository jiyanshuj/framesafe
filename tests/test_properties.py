"""Property-based tests using Hypothesis."""

from __future__ import annotations

import datetime
import json
import math

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from framesafe import (
    JS_MAX_SAFE_INTEGER,
    FrameSafeError,
    SerializationPolicy,
    dumps,
    inspect,
    serialize,
    serialize_with_report,
)
from framesafe.converters import _convert_with_state, _TraversalState
from framesafe.diagnostics.report import DiagnosticCollector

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


@st.composite
def _random_dataframes(draw: st.DrawFn) -> pd.DataFrame:
    n_rows = draw(st.integers(min_value=0, max_value=5))
    ints = draw(
        st.lists(
            st.integers(min_value=-(2**60), max_value=2**60),
            min_size=n_rows,
            max_size=n_rows,
        )
    )
    uints64 = draw(
        st.lists(
            st.integers(min_value=0, max_value=2**64 - 1),
            min_size=n_rows,
            max_size=n_rows,
        )
    )
    nullable_uints64 = draw(
        st.lists(
            st.one_of(
                st.none(),
                st.integers(min_value=0, max_value=2**63 + 50),
            ),
            min_size=n_rows,
            max_size=n_rows,
        )
    )
    nullable_ints = draw(
        st.lists(
            st.one_of(
                st.none(),
                st.integers(min_value=-1000, max_value=JS_MAX_SAFE_INTEGER + 10),
            ),
            min_size=n_rows,
            max_size=n_rows,
        )
    )
    floats64 = draw(
        st.lists(
            st.floats(allow_nan=True, allow_infinity=True, width=64),
            min_size=n_rows,
            max_size=n_rows,
        )
    )
    nullable_floats32 = draw(
        st.lists(
            st.one_of(
                st.none(),
                st.floats(allow_nan=True, allow_infinity=True, width=32),
            ),
            min_size=n_rows,
            max_size=n_rows,
        )
    )
    nullable_floats64 = draw(
        st.lists(
            st.one_of(
                st.none(),
                st.floats(allow_nan=True, allow_infinity=True, width=64),
            ),
            min_size=n_rows,
            max_size=n_rows,
        )
    )
    floats16 = draw(
        st.lists(
            st.floats(allow_nan=True, allow_infinity=True, width=16),
            min_size=n_rows,
            max_size=n_rows,
        )
    )
    floats32 = draw(
        st.lists(
            st.floats(allow_nan=True, allow_infinity=True, width=32),
            min_size=n_rows,
            max_size=n_rows,
        )
    )
    bools = draw(st.lists(st.booleans(), min_size=n_rows, max_size=n_rows))
    nullable_bools = draw(
        st.lists(
            st.one_of(st.none(), st.booleans()),
            min_size=n_rows,
            max_size=n_rows,
        )
    )
    strs = draw(
        st.lists(
            st.one_of(st.none(), st.text(max_size=6)),
            min_size=n_rows,
            max_size=n_rows,
        )
    )
    cats = draw(
        st.lists(
            st.sampled_from([None, "a", "b", "c"]),
            min_size=n_rows,
            max_size=n_rows,
        )
    )
    dts = draw(
        st.lists(
            st.one_of(
                st.none(),
                st.datetimes(
                    min_value=datetime.datetime(2000, 1, 1),
                    max_value=datetime.datetime(2050, 1, 1),
                    timezones=st.just(datetime.timezone.utc),
                ),
            ),
            min_size=n_rows,
            max_size=n_rows,
        )
    )
    naive_dts = draw(
        st.lists(
            st.one_of(
                st.none(),
                st.datetimes(
                    min_value=datetime.datetime(2000, 1, 1),
                    max_value=datetime.datetime(2050, 1, 1),
                ),
            ),
            min_size=n_rows,
            max_size=n_rows,
        )
    )
    tds = draw(
        st.lists(
            st.one_of(
                st.none(),
                st.timedeltas(
                    min_value=datetime.timedelta(seconds=-1000),
                    max_value=datetime.timedelta(days=30),
                ),
            ),
            min_size=n_rows,
            max_size=n_rows,
        )
    )
    obj_strs = draw(
        st.lists(
            st.one_of(st.none(), st.text(max_size=6)),
            min_size=n_rows,
            max_size=n_rows,
        )
    )
    return pd.DataFrame(
        {
            "i64": np.array(ints, dtype=np.int64),
            "u64": np.array(uints64, dtype=np.uint64),
            "ni": pd.array(nullable_ints, dtype="Int64"),
            "nu64": pd.array(nullable_uints64, dtype="UInt64"),
            "f64": np.array(floats64, dtype=np.float64),
            "nf64": pd.array(nullable_floats64, dtype="Float64"),
            "f32": np.array(floats32, dtype=np.float32),
            "nf32": pd.array(nullable_floats32, dtype="Float32"),
            "f16": np.array(floats16, dtype=np.float16),
            "b": np.array(bools, dtype=bool),
            "nb": pd.array(nullable_bools, dtype="boolean"),
            "s": pd.array(strs, dtype="string"),
            "os": pd.Series(obj_strs, dtype=object),
            "c": pd.Categorical(cats, categories=["a", "b", "c"]),
            "dt": pd.to_datetime(dts, utc=True),
            "ndt": pd.to_datetime(naive_dts),
            "td": pd.to_timedelta(tds),
        }
    )


@given(
    _random_dataframes(),
    st.sampled_from(["null", "error", "string"]),
    st.sampled_from(["null", "error"]),
    st.sampled_from(["iso", "epoch_ms"]),
    st.sampled_from(["allow", "error", "stringify"]),
    st.sampled_from(["shortest", "widen"]),
    st.sampled_from(["include", "drop", "error"]),
    st.sampled_from(["range", "named", "datetime", "multi_named", "multi_unnamed"]),
    st.sampled_from([False, True]),
    st.sampled_from(["join", "nest"]),
)
@settings(max_examples=25, deadline=None)
def test_vectorized_fast_path_matches_slow_path_on_random_frames(
    df: pd.DataFrame,
    inf_mode: str,
    nan_mode: str,
    datetime_mode: str,
    js_safe_integers: str,
    float32_mode: str,
    index_mode: str,
    index_kind: str,
    use_multiindex_cols: bool,
    multiindex_mode: str,
) -> None:
    if len(df) > 0 and index_kind != "range":
        df = df.copy()
        if index_kind == "named":
            df.index = pd.Index([f"r{i}" for i in range(len(df))], name="row_key")
        elif index_kind == "datetime":
            df.index = pd.date_range("2026-01-01", periods=len(df), freq="h", tz="UTC")
            df.index.name = "ts_idx"
        elif index_kind == "multi_named":
            df.index = pd.MultiIndex.from_tuples(
                [(f"g{i % 2}", i) for i in range(len(df))],
                names=["grp", "step"],
            )
        else:
            df.index = pd.MultiIndex.from_tuples(
                [(f"g{i % 2}", i) for i in range(len(df))]
            )

    if use_multiindex_cols:
        df = df.copy()
        df.columns = pd.MultiIndex.from_tuples([("grp", str(c)) for c in df.columns])

    policy = SerializationPolicy(
        inf_mode=inf_mode,  # type: ignore[arg-type]
        nan_mode=nan_mode,  # type: ignore[arg-type]
        datetime_mode=datetime_mode,  # type: ignore[arg-type]
        js_safe_integers=js_safe_integers,  # type: ignore[arg-type]
        float32_mode=float32_mode,  # type: ignore[arg-type]
        index=index_mode,  # type: ignore[arg-type]
        multiindex_mode=multiindex_mode,  # type: ignore[arg-type]
    )

    # Compare inspect() (fast vs slow)
    fast_report = inspect(df, policy=policy)
    slow_collector = DiagnosticCollector()
    slow_state = _TraversalState(
        policy=policy,
        seen=set(),
        collector=slow_collector,
        raise_on_error=False,
        build_output=False,
        force_slow_path=True,
    )
    _convert_with_state(df, slow_state, "$", 0)
    slow_report = slow_collector.build_report()
    assert fast_report == slow_report

    # Compare serialize() (fast vs slow)
    if fast_report.is_serializable:
        fast_out = serialize(df, policy=policy)
        slow_out_state = _TraversalState(
            policy=policy,
            seen=set(),
            collector=None,
            raise_on_error=True,
            build_output=True,
            force_slow_path=True,
        )
        slow_out = _convert_with_state(df, slow_out_state, "$", 0)
        assert fast_out == slow_out
    else:
        with pytest.raises(FrameSafeError):
            serialize(df, policy=policy)
