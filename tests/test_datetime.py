"""Tests for datetime, date, time, timedelta, Timestamp, and Period."""

from __future__ import annotations

import datetime

import numpy as np
import pandas as pd

from framesafe import serialize


def test_iso_datetime_and_timedelta_serialization() -> None:
    tz_utc = datetime.timezone.utc
    payload = {
        "py_dt": datetime.datetime(2026, 3, 10, 14, 30, 0, tzinfo=tz_utc),
        "py_date": datetime.date(2026, 3, 10),
        "py_time": datetime.time(14, 30, 5),
        "py_td": datetime.timedelta(minutes=5),
        "pd_ts": pd.Timestamp("2026-03-10T14:30:00+00:00"),
        "pd_nat": pd.NaT,
        "pd_td": pd.Timedelta(seconds=45),
        "np_dt64": np.datetime64("2026-03-10T14:30:00"),
        "np_dt64_nat": np.datetime64("NaT"),
        "np_td64": np.timedelta64(90, "s"),
        "np_td64_nat": np.timedelta64("NaT"),
        "pd_period": pd.Period("2026-03", freq="M"),
    }
    assert serialize(payload) == {
        "py_dt": "2026-03-10T14:30:00+00:00",
        "py_date": "2026-03-10",
        "py_time": "14:30:05",
        "py_td": "P0DT0H5M0S",
        "pd_ts": "2026-03-10T14:30:00+00:00",
        "pd_nat": None,
        "pd_td": "P0DT0H0M45S",
        "np_dt64": "2026-03-10T14:30:00",
        "np_dt64_nat": None,
        "np_td64": "P0DT0H1M30S",
        "np_td64_nat": None,
        "pd_period": "2026-03",
    }


def test_epoch_ms_datetime_mode() -> None:
    payload = {
        "pd_ts": pd.Timestamp("2026-01-01T00:00:00Z"),
        "py_dt": datetime.datetime(2026, 1, 1, 0, 0, 0, tzinfo=datetime.timezone.utc),
        "py_date": datetime.date(2026, 1, 1),
        "np_dt64": np.datetime64("2026-01-01T00:00:00"),
        "pre_1970": pd.Timestamp("1969-12-31T23:59:59.500Z"),
        "far_future_s": pd.Timestamp("2300-01-01T00:00:00Z").as_unit("s"),
        "tz_kolkata": pd.Timestamp("2026-06-01T12:00:00", tz="Asia/Kolkata"),
    }
    assert serialize(payload, datetime_mode="epoch_ms") == {
        "pd_ts": 1767225600000,
        "py_dt": 1767225600000,
        "py_date": 1767225600000,
        "np_dt64": 1767225600000,
        "pre_1970": -500,
        "far_future_s": 10413792000000,
        "tz_kolkata": 1780295400000,
    }


def test_python_datetime_and_pandas_timestamp_epoch_ms_consistency() -> None:
    for iso in (
        "2026-01-01T00:00:00.000900+00:00",
        "1969-12-31T23:59:59.000900+00:00",
        "1969-12-31T23:59:59.500900+00:00",
    ):
        dt = datetime.datetime.fromisoformat(iso)
        ts = pd.Timestamp(iso)
        assert serialize(dt, datetime_mode="epoch_ms") == serialize(
            ts, datetime_mode="epoch_ms"
        )
