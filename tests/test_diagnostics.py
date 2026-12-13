"""Tests for FrameSafe Doctor diagnostics (`inspect` and `serialize_with_report`)."""

from __future__ import annotations

import io
import json

import numpy as np
import pandas as pd
import pytest

from framesafe import (
    JS_MAX_SAFE_INTEGER,
    SerializationPolicy,
    UnsupportedTypeError,
    inspect,
    serialize,
    serialize_with_report,
)


class _OpaqueToken:
    def __repr__(self) -> str:
        return "SECRET_TOKEN_XYZ"


def test_inspect_aggregates_multiple_issues_without_raising() -> None:
    df = pd.DataFrame(
        [
            [
                i,
                float("nan") if i < 12 else 0.5,
                JS_MAX_SAFE_INTEGER + 10 if i == 0 else 10,
                np.inf if i == 1 else 1.0,
                pd.Timestamp("2026-01-01T00:00:00Z"),
                _OpaqueToken() if i == 3 else "ok",
            ]
            for i in range(15)
        ],
        columns=[
            "customer_id",
            "confidence",
            "transaction_id",
            "ratio",
            "created_at",
            "customer_id",  # duplicate column
        ],
        index=[f"row-{i}" for i in range(15)],
    )

    report = inspect(df, index="drop")
    codes = {issue.code for issue in report.issues}
    assert {"FS001", "FS002", "FS003", "FS004", "FS005", "FS006", "FS007"} <= codes
    assert not report.is_serializable
    assert len(report.errors) >= 2  # FS001 + FS004

    dropped_issue = next(i for i in report.issues if i.code == "FS007")
    assert dropped_issue.severity == "warning"

    missing_issue = next(i for i in report.issues if i.code == "FS002")
    assert missing_issue.column == "confidence"
    assert missing_issue.count == 12
    assert len(missing_issue.sample_rows) == 5

    assert report.transformations.nan_to_null == 12
    assert report.transformations.inf_to_null == 1
    assert report.transformations.integers_unsafe_for_js == 1
    assert report.transformations.timestamps_converted == 15
    assert report.transformations.dropped_index_labels == 15
    assert "float64" in report.dtypes

    buf = io.StringIO()
    report.print(file=buf)
    rendered = buf.getvalue()
    assert "FrameSafe Doctor" in rendered
    assert "FS001" in rendered
    assert "SECRET_TOKEN_XYZ" not in rendered
    assert str(JS_MAX_SAFE_INTEGER + 10) not in rendered

    # Report itself must be strictly JSON-serializable.
    json.dumps(report.to_dict(), allow_nan=False)


def test_inspect_privacy_opt_in_include_values() -> None:
    payload = {"bad": _OpaqueToken(), "big": JS_MAX_SAFE_INTEGER + 99}
    private_report = inspect(payload)
    public_report = inspect(payload, include_values=True)

    assert all(not issue.sample_values for issue in private_report.issues)
    assert "SECRET_TOKEN_XYZ" not in json.dumps(private_report.to_dict())

    bad_issue = next(i for i in public_report.issues if i.code == "FS001")
    assert bad_issue.sample_values == ("SECRET_TOKEN_XYZ",)


def test_inspect_max_issues_truncation_and_resource_errors() -> None:
    payload = {"a": object(), "b": lambda: 1, "c": 1 + 2j, "d": float("nan")}
    report = inspect(payload, max_issues=2)
    assert len(report.issues) == 2
    assert report.truncated is True

    truncated_err = inspect({"warning": float("nan"), "bad": 1 + 2j}, max_issues=1)
    assert truncated_err.truncated is True
    assert truncated_err.is_serializable is False

    cyclic: list[object] = []
    cyclic.append(cyclic)
    cycle_report = inspect(cyclic)
    assert any(i.code == "FS008" for i in cycle_report.issues)
    assert not cycle_report.is_serializable

    deep: list[object] = []
    cur = deep
    for _ in range(50):
        nxt: list[object] = []
        cur.append(nxt)
        cur = nxt
    depth_report = inspect(deep, max_depth=10)
    assert any(i.code == "FS009" for i in depth_report.issues)

    obj_report = inspect([1, 2, 3, 4, 5], max_objects=3)
    assert any(i.code == "FS009" for i in obj_report.issues)


def test_serialize_with_report_matches_serialize_and_inspect() -> None:
    df = pd.DataFrame(
        {
            "id": pd.array([1, pd.NA, JS_MAX_SAFE_INTEGER + 5], dtype="Int64"),
            "score": [0.95, np.nan, np.inf],
            "ts": [
                pd.Timestamp("2026-01-01T00:00:00Z"),
                pd.NaT,
                pd.Timestamp("2026-01-02T00:00:00Z"),
            ],
            "dur": [pd.Timedelta(minutes=1), pd.NaT, pd.Timedelta(minutes=2)],
        },
        index=pd.Index(["r1", "r2", "r3"], name="row_id"),
    )

    result = serialize_with_report(df)
    inspected = inspect(df)
    assert result.data == serialize(df)
    assert result.report == inspected
    assert result.report.is_serializable is True
    assert result.data[0]["row_id"] == "r1"
    assert result.report.transformations.dropped_index_labels == 0

    dropped_res = serialize_with_report(df, index="drop")
    assert dropped_res.report == inspect(df, index="drop")
    assert dropped_res.report.is_serializable is True
    assert dropped_res.report.transformations.na_to_null == 1
    assert dropped_res.report.transformations.nan_to_null == 1
    assert dropped_res.report.transformations.nat_to_null == 2
    assert dropped_res.report.transformations.inf_to_null == 1
    assert dropped_res.report.transformations.timestamps_converted == 2
    assert dropped_res.report.transformations.timedeltas_converted == 2
    assert dropped_res.report.transformations.integers_unsafe_for_js == 1
    assert dropped_res.report.transformations.dropped_index_labels == 3
    fs007_warn = next(i for i in dropped_res.report.issues if i.code == "FS007")
    assert fs007_warn.severity == "warning"

    err_report = inspect(df, index="error")
    assert err_report.is_serializable is False
    fs007_err = next(i for i in err_report.issues if i.code == "FS007")
    assert fs007_err.severity == "error"

    series_report = inspect(pd.Series([1, 2], index=["a", "b"]))
    series_fs007 = next(i for i in series_report.issues if i.code == "FS007")
    assert series_fs007.severity == "warning"

    with pytest.raises(UnsupportedTypeError):
        serialize_with_report({"bad": 1 + 2j})


def test_inspect_numpy_ndarray_unsafe_js_int_and_policy_parity() -> None:
    arr = np.array([1, JS_MAX_SAFE_INTEGER + 1], dtype=np.int64)
    r_allow = inspect(arr, js_safe_integers="allow")
    assert r_allow.is_serializable is True
    assert r_allow.transformations.integers_unsafe_for_js == 1
    assert any(i.code == "FS003" and i.severity == "warning" for i in r_allow.issues)

    r_err = inspect(arr, js_safe_integers="error")
    assert r_err.is_serializable is False
    assert any(i.code == "FS003" and i.severity == "error" for i in r_err.issues)

    policy = SerializationPolicy(inf_mode="string", js_safe_integers="stringify")
    res = serialize_with_report({"arr": arr, "x": np.inf}, policy=policy)
    assert res.data == {"arr": [1, str(JS_MAX_SAFE_INTEGER + 1)], "x": "Infinity"}
    assert res.report.transformations.integers_stringified_for_js == 1
    assert res.report.transformations.inf_to_string == 1


def test_inspect_flags_float32_widening_with_fs011() -> None:
    df = pd.DataFrame({"p": pd.Series([0.1, 0.2], dtype="float32")})
    short_report = inspect(df)
    assert not any(i.code == "FS011" for i in short_report.issues)

    widen_report = inspect(df, float32_mode="widen")
    fs011 = [i for i in widen_report.issues if i.code == "FS011"]
    assert len(fs011) == 1
    assert fs011[0].severity == "warning"
    assert fs011[0].column == "p"
    assert fs011[0].count == 2


def test_report_to_json_and_to_markdown() -> None:
    df = pd.DataFrame(
        {
            "score": [0.95, np.nan],
            "tx_id": [1, JS_MAX_SAFE_INTEGER + 1],
            "bad|col": [1, 1 + 2j],
        }
    )
    report = inspect(df)

    json_str = report.to_json()
    parsed = json.loads(json_str)
    assert parsed["is_serializable"] is False
    assert parsed["error_count"] >= 1
    assert parsed["transformations"]["nan_to_null"] == 1
    assert any(issue["code"] == "FS001" for issue in parsed["issues"])

    md = report.to_markdown()
    assert "# FrameSafe Doctor Report" in md
    assert "**Status:** Not serializable" in md
    assert "| Code | Severity | Location | Affected | Details | Suggestion |" in md
    assert "`FS001`" in md
    assert "bad\\|col" in md
    assert "`nan_to_null`: 1" in md

    clean_report = inspect({"ok": [1, 2, 3]})
    assert "**Status:** Serializable" in clean_report.to_markdown()
    assert "No issues detected." in clean_report.to_markdown()


def test_retained_vs_total_issue_counts_and_truncated_warnings() -> None:
    payload = {
        "ts": pd.Timestamp("2026-01-01T00:00:00Z"),  # FS006 info (retained #1)
        "nan_val": float("nan"),  # FS002 warning (truncated!)
        "inf_val": float("inf"),  # FS005 warning (truncated!)
        "bad_1": 1 + 2j,  # FS001 error (truncated!)
        "bad_2": 3 + 4j,  # FS001 error (truncated!)
    }
    report = inspect(payload, max_issues=1)
    assert report.truncated is True
    assert report.is_serializable is False
    assert report.has_warnings is True
    assert report.retained_issue_count == 1
    assert len(report.infos) == 1
    assert len(report.warnings) == 0
    assert len(report.errors) == 0
    assert report.total_info_count == 1
    assert report.total_warning_count == 2
    assert report.total_error_count == 2
    assert report.total_detected_issues == 5
    assert report.total_affected_count == 5

    rendered = report.format()
    assert "Retained 1 of 5 detected issues" in rendered
    assert "Total detected: errors=2, warnings=2, info=1" in rendered

    md = report.to_markdown()
    assert "Retained issues (1):" in md
    assert (
        "**Total detected issues (5):** 2 errors, 2 warnings, 1 info (5 affected)" in md
    )

    parsed = json.loads(report.to_json())
    assert parsed["retained_issue_count"] == 1
    assert parsed["total_detected_issues"] == 5
    assert parsed["total_error_count"] == 2
    assert parsed["total_warning_count"] == 2
    assert parsed["has_warnings"] is True
    assert parsed["error_count"] == 0
    assert parsed["warning_count"] == 0
