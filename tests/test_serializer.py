"""Tests for DataFrame serialization, nested structures, policies, and errors."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from framesafe import (
    JS_MAX_SAFE_INTEGER,
    FrameSafeError,
    KeyCollisionError,
    MaxDepthExceededError,
    MaxObjectsExceededError,
    MaxOutputSizeExceededError,
    NonDefaultIndexError,
    SerializationPolicy,
    UnsafeIntegerError,
    UnsupportedTypeError,
    dumps,
    serialize,
    to_json_compatible,
)


class _CustomObject:
    pass


def test_dataframe_to_records_and_dumps() -> None:
    df = pd.DataFrame(
        {
            "name": ["Alex", "John"],
            "score": [95.5, float("nan")],
            "active": [True, False],
        }
    )

    records = serialize(df)
    assert records == [
        {"name": "Alex", "score": 95.5, "active": True},
        {"name": "John", "score": None, "active": False},
    ]
    assert to_json_compatible(df) == records

    raw = dumps(df)
    assert "NaN" not in raw
    assert json.loads(raw) == records


def test_dataframe_empty_and_zero_columns() -> None:
    assert serialize(pd.DataFrame()) == []
    assert serialize(pd.DataFrame(columns=["a", "b"])) == []
    assert serialize(pd.DataFrame(index=pd.RangeIndex(0, 2))) == [{}, {}]
    assert serialize(pd.DataFrame(index=[0, 1])) == [{"index": 0}, {"index": 1}]
    assert serialize(pd.DataFrame(index=[0, 1]), index="drop") == [{}, {}]


def test_dataframe_mixed_dtypes_and_precision() -> None:
    big_int = 9_007_199_254_740_995  # Exceeds 2**53
    precise_float = 1.1234567890123456
    df = pd.DataFrame(
        {
            "big": [big_int],
            "val": [precise_float],
            "tier": pd.Series(pd.Categorical(["gold"])),
        }
    )

    records = serialize(df)
    assert records == [{"big": big_int, "val": precise_float, "tier": "gold"}]
    assert type(records[0]["big"]) is int


def test_dataframe_non_string_and_duplicate_columns() -> None:
    df_int_cols = pd.DataFrame(
        [[10, 20]], columns=[np.int64(1), pd.Timestamp("2026-01-01")]
    )
    assert serialize(df_int_cols) == [{1: 10, "2026-01-01T00:00:00": 20}]

    df_dup = pd.DataFrame([[1, 2]], columns=["a", "a"])
    with pytest.raises(KeyCollisionError, match=r"columns\[1\]"):
        serialize(df_dup)

    df_empty_dup = pd.DataFrame(columns=["a", "a"])
    with pytest.raises(KeyCollisionError, match=r"columns\[1\]"):
        serialize(df_empty_dup)

    df_json_dup = pd.DataFrame([[1, 2]], columns=[1, "1"])
    with pytest.raises(KeyCollisionError, match=r"JSON key '1'|key '1'"):
        serialize(df_json_dup)


@pytest.mark.parametrize("cols", [[1, True], [0, False], [1.0, True]])
def test_dataframe_python_equivalent_columns_raise_key_collision(
    cols: list[object],
) -> None:
    df = pd.DataFrame([[10, 20]], columns=cols)
    with pytest.raises(KeyCollisionError, match=r"columns\[1\]"):
        serialize(df)


def test_dataframe_multiindex() -> None:
    mi_cols = pd.MultiIndex.from_tuples([("a", "x"), ("a", "y")])
    df_mi_cols = pd.DataFrame([[1, 2]], columns=mi_cols)
    assert serialize(df_mi_cols) == [{"a_x": 1, "a_y": 2}]
    assert serialize(df_mi_cols, multiindex_sep=".") == [{"a.x": 1, "a.y": 2}]
    assert serialize(df_mi_cols, multiindex_mode="nest") == [{"a": {"x": 1, "y": 2}}]

    # Mixed-depth columns with trailing empty labels trim cleanly in both modes.
    mixed_cols = pd.MultiIndex.from_tuples(
        [("id", ""), ("metrics", "f1"), ("metrics", "loss")]
    )
    df_mixed = pd.DataFrame([[7, np.float32(0.1), np.nan]], columns=mixed_cols)
    assert serialize(df_mixed) == [{"id": 7, "metrics_f1": 0.1, "metrics_loss": None}]
    assert serialize(df_mixed, multiindex_mode="nest") == [
        {"id": 7, "metrics": {"f1": 0.1, "loss": None}}
    ]

    # Joined and nested MultiIndex collisions are still caught cleanly.
    dup_join = pd.DataFrame(
        [[1, 2]], columns=pd.MultiIndex.from_tuples([("a", "b"), ("a_b", "")])
    )
    with pytest.raises(KeyCollisionError):
        serialize(dup_join)
    dup_nest = pd.DataFrame(
        [[1, 2]], columns=pd.MultiIndex.from_tuples([("a", ""), ("a", "x")])
    )
    with pytest.raises(KeyCollisionError):
        serialize(dup_nest, multiindex_mode="nest")

    # Non-default single & MultiIndex row indexes preserve data by default.
    df_named_idx = pd.DataFrame(
        {"price": [10.0, 20.0]},
        index=pd.Index(["AAPL", "MSFT"], name="ticker"),
    )
    assert serialize(df_named_idx) == [
        {"ticker": "AAPL", "price": 10.0},
        {"ticker": "MSFT", "price": 20.0},
    ]
    assert serialize(df_named_idx, index="drop") == [{"price": 10.0}, {"price": 20.0}]
    with pytest.raises(NonDefaultIndexError):
        serialize(df_named_idx, index="error")

    mi_rows = pd.MultiIndex.from_tuples(
        [("US", "AAPL"), ("EU", "SAP")],
        names=["region", "ticker"],
    )
    df_mi_rows = pd.DataFrame([[1, 2], [3, 4]], index=mi_rows, columns=mi_cols)
    assert serialize(df_mi_rows) == [
        {"region": "US", "ticker": "AAPL", "a_x": 1, "a_y": 2},
        {"region": "EU", "ticker": "SAP", "a_x": 3, "a_y": 4},
    ]
    assert serialize(df_mi_rows, multiindex_mode="nest") == [
        {"region": "US", "ticker": "AAPL", "a": {"x": 1, "y": 2}},
        {"region": "EU", "ticker": "SAP", "a": {"x": 3, "y": 4}},
    ]
    assert serialize(df_mi_rows, index="drop") == [
        {"a_x": 1, "a_y": 2},
        {"a_x": 3, "a_y": 4},
    ]

    # Unnamed MultiIndex levels expand to level_0/level_1 cleanly.
    unnamed_mi = pd.MultiIndex.from_tuples([("a", "x"), ("b", "y")])
    assert serialize(pd.DataFrame({"v": [1, 2]}, index=unnamed_mi)) == [
        {"level_0": "a", "level_1": "x", "v": 1},
        {"level_0": "b", "level_1": "y", "v": 2},
    ]
    colliding_idx = pd.DataFrame({"index": [10]}, index=["row1"])
    with pytest.raises(KeyCollisionError):
        serialize(colliding_idx)

    assert serialize(mi_cols) == [["a", "x"], ["a", "y"]]


@pytest.mark.parametrize(
    "colliding_dict",
    [
        {None: "a", float("nan"): "b"},
        {1: "int", "1": "str"},
        {True: "bool", "true": "str"},
        {None: "none", "null": "str"},
        {float("inf"): "inf", "null": "str"},
        {pd.Timestamp("2026-01-01"): "ts", "2026-01-01T00:00:00": "s"},
    ],
)
def test_dict_key_collisions_raise_key_collision_error(
    colliding_dict: dict[object, object],
) -> None:
    with pytest.raises(KeyCollisionError):
        serialize(colliding_dict)


def test_nested_structures_series_index_and_categorical() -> None:
    payload = {
        "series": pd.Series([1, pd.NA, 3], dtype="Int64"),
        "index": pd.Index([pd.Timestamp("2026-02-01"), pd.NaT]),
        "cat": pd.Categorical(["low", "high", None]),
        "tuple_items": (np.int64(7), {"arr": np.array([1.0, np.nan])}),
        "df": pd.DataFrame(
            {"meta": [{"vals": np.array([1, np.nan])}, {"vals": (2, pd.NA)}]}
        ),
    }

    assert serialize(payload) == {
        "series": [1, None, 3],
        "index": ["2026-02-01T00:00:00", None],
        "cat": ["low", "high", None],
        "tuple_items": [7, {"arr": [1.0, None]}],
        "df": [
            {"meta": {"vals": [1.0, None]}},
            {"meta": {"vals": [2, None]}},
        ],
    }


def test_original_inputs_are_not_mutated() -> None:
    df = pd.DataFrame(
        {"a": [1.0, np.nan, np.inf], "b": [pd.Timestamp("2026-01-01"), pd.NaT, None]}
    )
    df_copy = df.copy(deep=True)
    arr = np.array([[1.0, np.nan], [np.inf, 2.0]])
    arr_copy = arr.copy()
    nested = {"df": df, "arr": arr, "items": [np.int64(5), float("nan")]}

    result = serialize(nested)
    assert result["items"] == [5, None]
    assert df.equals(df_copy)
    assert np.array_equal(arr, arr_copy, equal_nan=True)
    assert isinstance(nested["items"][0], np.int64)
    assert np.isnan(nested["items"][1])


def test_serialization_policy_configuration_and_validation() -> None:
    policy = SerializationPolicy(
        inf_mode="string", nan_mode="null", datetime_mode="epoch_ms"
    )
    payload = {
        "inf": np.inf,
        "ts": pd.Timestamp("2026-01-01T00:00:00Z"),
    }
    assert serialize(payload, policy=policy) == {
        "inf": "Infinity",
        "ts": 1767225600000,
    }
    assert serialize(payload, policy=policy, inf_mode="null") == {
        "inf": None,
        "ts": 1767225600000,
    }

    with pytest.raises(ValueError, match="Invalid inf_mode"):
        SerializationPolicy(inf_mode="drop")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Invalid nan_mode"):
        SerializationPolicy(nan_mode="drop")  # type: ignore[arg-type]
    assert SerializationPolicy(decimal_mode="float").decimal_mode == "float"
    assert SerializationPolicy(bytes_mode="error").bytes_mode == "error"

    with pytest.raises(ValueError, match="Invalid decimal_mode"):
        SerializationPolicy(decimal_mode="int")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Invalid bytes_mode"):
        SerializationPolicy(bytes_mode="hex")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Invalid datetime_mode"):
        SerializationPolicy(datetime_mode="rfc")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Invalid max_depth"):
        SerializationPolicy(max_depth=0)
    with pytest.raises(ValueError, match="Invalid max_depth"):
        SerializationPolicy(max_depth=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Invalid max_depth"):
        SerializationPolicy(max_depth=None)  # type: ignore[arg-type]


def test_max_depth_prevents_recursion_dos() -> None:
    deep: list[object] = []
    cur = deep
    for _ in range(1500):
        nxt: list[object] = []
        cur.append(nxt)
        cur = nxt

    with pytest.raises(MaxDepthExceededError, match=r"Maximum nesting depth \(128\)"):
        serialize(deep)

    assert serialize([[1, 2]], max_depth=2) == [[1, 2]]
    with pytest.raises(MaxDepthExceededError, match=r"Maximum nesting depth \(1\)"):
        serialize([[1, 2]], max_depth=1)


def test_dumps_rejects_allow_nan_true_and_forwards_kwargs() -> None:
    with pytest.raises(ValueError, match="allow_nan=True is not permitted"):
        dumps({"a": 1}, allow_nan=True)

    assert (
        dumps({"a": 1}, allow_nan=False, indent=2, sort_keys=True) == '{\n  "a": 1\n}'
    )


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"cls": json.JSONEncoder},
        {"default": str},
        {"skipkeys": True},
        {"check_circular": False},
        {"allow_nan": "no"},
        {"ensure_ascii": "yes"},
        {"sort_keys": 1},
        {"separators": ("", "")},
        {"separators": (",", "NaN:")},
        {"separators": (", ,", ":")},
        {"separators": (",\u00a0", ":")},
        {"separators": (",", ":\u2003")},
        {"separators": (",\u2028", ":")},
        {"separators": (",", ":\x85")},
        {"indent": "invalid"},
        {"indent": "\u00a0"},
        {"indent": "\u2003"},
        {"indent": "\u3000"},
        {"indent": "\v"},
        {"indent": "\f"},
        {"indent": "\u2028"},
    ],
)
def test_dumps_blocks_strict_json_bypasses(bad_kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        dumps({"a": 1, "b": 2}, **bad_kwargs)


def test_dumps_accepts_rfc8259_whitespace_and_policy_consistency() -> None:
    from framesafe import inspect, serialize_with_report

    formatted = dumps({"a": 1, "b": 2}, indent=" \t", separators=(",\n", ": "))
    assert json.loads(formatted) == {"a": 1, "b": 2}

    policy = SerializationPolicy(
        inf_mode="string",
        nan_mode="null",
        datetime_mode="epoch_ms",
        js_safe_integers="stringify",
        float32_mode="shortest",
        decimal_mode="float",
        bytes_mode="base64",
        index="include",
        multiindex_mode="nest",
    )
    df = pd.DataFrame(
        [[np.float32(0.1), np.inf, 9_007_199_254_740_995]],
        index=pd.Index([pd.Timestamp("2026-01-01T00:00:00Z")], name="ts"),
        columns=pd.MultiIndex.from_tuples([("m", "p"), ("m", "inf"), ("m", "id")]),
    )
    expected = serialize(df, policy=policy)
    assert json.loads(dumps(df, policy=policy)) == expected
    with_report = serialize_with_report(df, policy=policy)
    assert with_report.data == expected
    assert with_report.report == inspect(df, policy=policy)


def test_dumps_rejects_unknown_kwargs() -> None:
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        dumps({"a": 1}, unknown_flag=True)


def test_js_safe_integer_modes_and_resource_limits() -> None:
    unsafe = JS_MAX_SAFE_INTEGER + 2
    payload = {"id": np.int64(unsafe), "arr": np.array([1, unsafe], dtype=np.int64)}

    assert serialize(payload, js_safe_integers="allow") == {
        "id": unsafe,
        "arr": [1, unsafe],
    }
    assert serialize(payload, js_safe_integers="stringify") == {
        "id": str(unsafe),
        "arr": [1, str(unsafe)],
    }
    with pytest.raises(UnsafeIntegerError, match=r"\$\['id'\]"):
        serialize(payload, js_safe_integers="error")

    with pytest.raises(
        MaxObjectsExceededError,
        match=r"Maximum object count \(3\).*max_objects=None",
    ):
        serialize([1, 2, 3, 4], max_objects=3)

    # Default policy allows >1M objects (e.g., 1M x 8 DataFrame) without opt-in limit
    big_df = pd.DataFrame(
        {f"c{i}": np.arange(1_000_000, dtype=np.int64) for i in range(8)}
    )
    assert len(serialize(big_df)) == 1_000_000

    with pytest.raises(
        MaxOutputSizeExceededError, match=r"max_output_bytes \(5 bytes\)"
    ):
        dumps({"hello": "world"}, max_output_bytes=5)


@pytest.mark.parametrize(
    ("bad_value", "expected_type"),
    [
        (1 + 2j, "complex"),
        (np.complex128(1 + 2j), "complex128"),
        (_CustomObject(), "_CustomObject"),
    ],
)
def test_unsupported_types_raise_descriptive_error(
    bad_value: object,
    expected_type: str,
) -> None:
    payload = {"outer": [{"inner": bad_value}]}
    with pytest.raises(UnsupportedTypeError) as exc_info:
        serialize(payload)

    err = exc_info.value
    assert isinstance(err, TypeError)
    assert isinstance(err, FrameSafeError)
    assert expected_type in str(err)
    assert "$['outer'][0]['inner']" in str(err)


def test_bytes_mode_error_rejects_bytes() -> None:
    with pytest.raises(UnsupportedTypeError, match="bytes"):
        serialize(b"raw-bytes", bytes_mode="error")
    with pytest.raises(UnsupportedTypeError, match="bytes_"):
        serialize(np.bytes_(b"np-bytes"), bytes_mode="error")


def test_unsupported_dict_key_and_dataframe_cell() -> None:
    with pytest.raises(UnsupportedTypeError, match=r"\$\.<key>"):
        serialize({("a", "b"): 1})

    df = pd.DataFrame({"col": [1, _CustomObject()]})
    with pytest.raises(UnsupportedTypeError, match=r"\$\[1\]\['col'\]"):
        serialize(df)


def test_circular_reference_raises_and_shared_dag_succeeds() -> None:
    shared = [np.int64(1), float("nan")]
    dag = {"first": shared, "second": shared}
    assert serialize(dag) == {"first": [1, None], "second": [1, None]}

    cyclic_list: list[object] = []
    cyclic_list.append(cyclic_list)
    with pytest.raises(FrameSafeError, match="Circular reference detected"):
        serialize(cyclic_list)

    cyclic_dict: dict[str, object] = {}
    cyclic_dict["self"] = cyclic_dict
    with pytest.raises(FrameSafeError, match="Circular reference detected"):
        serialize(cyclic_dict)


def test_additional_pandas_and_numpy_dtypes_and_index_combinations() -> None:
    df = pd.DataFrame(
        {
            "i8": np.array([-128, 127], dtype=np.int8),
            "u8": np.array([0, 255], dtype=np.uint8),
            "ni8": pd.array([-5, pd.NA], dtype="Int8"),
            "nu16": pd.array([65535, pd.NA], dtype="UInt16"),
            "f16": np.array([0.5, np.nan], dtype=np.float16),
            "nf32": pd.array([0.1, pd.NA], dtype="Float32"),
            "nf64": pd.array([2.5, np.inf], dtype="Float64"),
            "per": pd.period_range("2026-01", periods=2, freq="M"),
            "dt_ms": np.array(["2026-01-01T00:00:00", "NaT"], dtype="datetime64[ms]"),
            "td_s": np.array([15, "NaT"], dtype="timedelta64[s]"),
            "sp": pd.arrays.SparseArray([0, 7], fill_value=0),
        },
        index=pd.DatetimeIndex(
            ["2026-01-01T00:00:00Z", "2026-01-02T00:00:00Z"],
            name="observed_at",
        ),
    )

    records_default = serialize(df)
    assert len(records_default) == 2
    assert records_default[0] == {
        "observed_at": "2026-01-01T00:00:00+00:00",
        "i8": -128,
        "u8": 0,
        "ni8": -5,
        "nu16": 65535,
        "f16": 0.5,
        "nf32": 0.1,
        "nf64": 2.5,
        "per": "2026-01",
        "dt_ms": "2026-01-01T00:00:00",
        "td_s": "P0DT0H0M15S",
        "sp": 0,
    }
    assert records_default[1] == {
        "observed_at": "2026-01-02T00:00:00+00:00",
        "i8": 127,
        "u8": 255,
        "ni8": None,
        "nu16": None,
        "f16": None,
        "nf32": None,
        "nf64": None,
        "per": "2026-02",
        "dt_ms": None,
        "td_s": None,
        "sp": 7,
    }

    records_epoch = serialize(
        df, datetime_mode="epoch_ms", inf_mode="string", index="drop"
    )
    assert records_epoch[0]["dt_ms"] == 1767225600000
    assert records_epoch[1]["nf64"] == "Infinity"
    assert "observed_at" not in records_epoch[0]
