"""Runtime PyArrow-backed Pandas dtype tests (executed when pyarrow is installed)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

pa = pytest.importorskip("pyarrow")

from framesafe import dumps, inspect, serialize  # noqa: E402
from framesafe.cli import main  # noqa: E402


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
    summary = report.transformations
    assert summary.na_to_null + summary.nat_to_null == 3
    assert summary.timestamps_converted == 2
    missing_issues = [issue for issue in report.issues if issue.code == "FS002"]
    assert sum(issue.count for issue in missing_issues) == 3
    assert {issue.column for issue in missing_issues} == {"id", "label", "ts"}


def test_pyarrow_real_parquet_cli_check(tmp_path: Path) -> None:
    pq_path = tmp_path / "payload.parquet"
    df = pd.DataFrame(
        {
            "id": [1, 2],
            "score": pd.Series([0.5, float("inf")], dtype="float64"),
        }
    )
    df.to_parquet(pq_path, index=False)

    assert main(["check", str(pq_path)]) == 0
    assert main(["check", str(pq_path), "--policy", "inf_mode=error"]) == 1
