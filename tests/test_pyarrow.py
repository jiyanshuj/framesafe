"""Runtime PyArrow-backed Pandas dtype tests (executed when pyarrow is installed)."""

from __future__ import annotations

import json

import pandas as pd
import pytest

pa = pytest.importorskip("pyarrow")

from framesafe import dumps, inspect, serialize  # noqa: E402


def test_pyarrow_backed_dataframe_columns() -> None:
    df = pd.DataFrame(
        {
            "id": pd.Series([1, pd.NA, 3], dtype="int64[pyarrow]"),
            "label": pd.Series(["a", pd.NA, "c"], dtype="string[pyarrow]"),
            "ts": pd.Series(
                [
                    pd.Timestamp("2026-01-01T00:00:00Z"),
                    pd.NaT,
                    pd.Timestamp("2026-01-02T00:00:00Z"),
                ],
                dtype=pd.ArrowDtype(pa.timestamp("ns", tz="UTC")),
            ),
        }
    )

    records = serialize(df)
    assert records == [
        {"id": 1, "label": "a", "ts": "2026-01-01T00:00:00+00:00"},
        {"id": None, "label": None, "ts": None},
        {"id": 3, "label": "c", "ts": "2026-01-02T00:00:00+00:00"},
    ]
    assert json.loads(dumps(df)) == records
    report = inspect(df)
    assert report.is_serializable is True
    assert report.transformations.na_to_null == 2
    assert report.transformations.nat_to_null == 1
