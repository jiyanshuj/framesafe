"""FastAPI integration example for FrameSafe."""

from __future__ import annotations

import numpy as np
import pandas as pd
from fastapi import FastAPI

from framesafe import serialize
from framesafe.integrations.fastapi import FrameSafeResponse

app = FastAPI(title="FrameSafe Analytics API")


@app.get("/metrics")
def get_metrics() -> FrameSafeResponse:
    """Return a FrameSafeResponse directly for DataFrame and NumPy payloads.

    Note: Returning a Response instance directly bypasses FastAPI's
    response_model validation and jsonable_encoder.
    """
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
    return FrameSafeResponse({"metrics": df, "counts": np.array([100, 95, 97])})


@app.get("/metrics-validated")
def get_metrics_validated() -> dict[str, object]:
    """Use serialize() if you want FastAPI response_model validation."""
    df = pd.DataFrame({"metric": ["accuracy"], "value": [0.97]})
    return serialize({"metrics": df})
