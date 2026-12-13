"""FastAPI integration example for FrameSafe."""

from __future__ import annotations

import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

from framesafe.integrations.fastapi import FrameSafeResponse, install

app = FastAPI(title="FrameSafe Analytics API")
install(app)


class MetricRow(BaseModel):
    metric: str
    value: float | None = None
    sampled_at: str | None = None


@app.get("/metrics")
def get_metrics():
    """Return a DataFrame and NumPy array directly after calling install(app)."""
    df = pd.DataFrame(
        {
            "metric": ["precision", "recall", "f1"],
            "value": [0.9412345678901234, np.nan, np.inf],
            "sampled_at": [
                pd.Timestamp("2026-06-01T00:00:00Z"),
                pd.Timestamp("2026-06-01T00:05:00Z"),
                pd.NaT,
            ],
        }
    )
    return {"metrics": df, "counts": np.array([100, 95, 97])}


@app.get("/metrics-validated", response_model=list[MetricRow])
def get_metrics_validated():
    """Response models still validate and filter FrameSafe-converted outputs."""
    return pd.DataFrame(
        {
            "metric": ["accuracy"],
            "value": pd.Series([0.97], dtype="float32"),
            "sampled_at": [pd.Timestamp("2026-06-01T00:10:00Z")],
        }
    )


@app.get("/metrics-manual")
def get_metrics_manual() -> FrameSafeResponse:
    """Direct FrameSafeResponse still works on individual endpoints."""
    return FrameSafeResponse({"counts": np.array([1, 2, 3])})
