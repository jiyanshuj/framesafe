"""Reproducible serialization benchmarks for FrameSafe.

Compares execution time and peak traced memory allocation across:
- framesafe.serialize(df)
- framesafe.dumps(df)
- pandas DataFrame.to_json(orient="records", date_format="iso")
- stdlib json.dumps(df.to_dict(orient="records"), allow_nan=False) (finite data only)
- orjson.dumps(framesafe.serialize(df)) (when orjson is installed)
"""

from __future__ import annotations

import json
import time
import tracemalloc
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

import framesafe

try:
    import orjson
except ImportError:  # pragma: no cover
    orjson = None  # type: ignore[assignment]


def _make_clean_df(rows: int) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        {
            "id": np.arange(rows, dtype=np.int64),
            "score": rng.random(rows),
            "active": rng.integers(0, 2, size=rows, dtype=np.bool_),
            "label": [f"item-{i % 50}" for i in range(rows)],
        }
    )


def _make_realistic_df(rows: int) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    scores = rng.random(rows)
    scores[::10] = np.nan
    scores[::25] = np.inf
    return pd.DataFrame(
        {
            "id": pd.Series(
                [i if i % 15 != 0 else pd.NA for i in range(rows)], dtype="Int64"
            ),
            "score": scores,
            "active": rng.integers(0, 2, size=rows, dtype=np.bool_),
            "created_at": pd.date_range(
                "2026-01-01", periods=rows, freq="min", tz="UTC"
            ),
            "label": [f"item-{i % 50}" for i in range(rows)],
        }
    )


def _measure(fn: Callable[[], Any], repeats: int = 5) -> tuple[float, float]:
    fn()  # Warm up
    times: list[float] = []
    peak_kb = 0.0
    for _ in range(repeats):
        tracemalloc.start()
        t0 = time.perf_counter()
        fn()
        elapsed = time.perf_counter() - t0
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        times.append(elapsed)
        peak_kb = max(peak_kb, peak / 1024.0)
    return min(times) * 1000.0, peak_kb


def run_suite(title: str, df: pd.DataFrame, *, include_stdlib: bool) -> None:
    print(f"\n=== {title} (rows={len(df)}, cols={len(df.columns)}) ===")
    cases: list[tuple[str, Callable[[], Any]]] = [
        ("framesafe.serialize", lambda: framesafe.serialize(df)),
        ("framesafe.dumps", lambda: framesafe.dumps(df)),
        (
            "pandas.to_json(records, iso)",
            lambda: df.to_json(orient="records", date_format="iso"),
        ),
    ]
    if include_stdlib:
        cases.append(
            (
                "stdlib json.dumps(to_dict)",
                lambda: json.dumps(df.to_dict(orient="records"), allow_nan=False),
            )
        )
    if orjson is not None:
        cases.append(
            (
                "orjson.dumps(framesafe.serialize)",
                lambda: orjson.dumps(framesafe.serialize(df)),
            )
        )

    for name, fn in cases:
        ms, peak_kb = _measure(fn)
        print(f"{name:<34} {ms:8.2f} ms   peak={peak_kb:9.1f} KiB")


def main() -> None:
    for size in (1_000, 10_000):
        run_suite(
            "Finite numeric/string DataFrame", _make_clean_df(size), include_stdlib=True
        )
        run_suite(
            "Realistic DataFrame (NA, NaN, inf, tz Timestamp)",
            _make_realistic_df(size),
            include_stdlib=False,
        )


if __name__ == "__main__":
    main()
