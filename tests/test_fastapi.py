"""Tests for optional FastAPI integration."""

from __future__ import annotations

import builtins
import importlib
import sys
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel

from framesafe import FrameSafeResponse as LazyFrameSafeResponse
from framesafe import SerializationPolicy
from framesafe.integrations.fastapi import FrameSafeResponse


class _StrictModel(BaseModel):
    expected_only: int


def test_fastapi_direct_framesafe_response() -> None:
    app = FastAPI()

    @app.get("/records")
    def get_records() -> FrameSafeResponse:
        df = pd.DataFrame(
            {
                "id": [np.int64(1), np.int64(2)],
                "score": [0.95, np.nan],
                "limit": [np.inf, -np.inf],
                "ts": [pd.Timestamp("2026-01-01T12:00:00Z"), pd.NaT],
            }
        )
        return FrameSafeResponse(
            {"rows": df, "extra": pd.NA},
            status_code=201,
            headers={"X-Custom": "framesafe"},
        )

    @app.get("/strict-inf")
    def get_strict_inf() -> FrameSafeResponse:
        return FrameSafeResponse({"val": np.float64(np.inf)}, inf_mode="error")

    @app.get("/policy")
    def get_with_policy() -> FrameSafeResponse:
        policy = SerializationPolicy(inf_mode="string", datetime_mode="epoch_ms")
        return FrameSafeResponse(
            {"inf": np.inf, "ts": pd.Timestamp("2026-01-01T00:00:00Z")},
            policy=policy,
        )

    client = TestClient(app)
    resp = client.get("/records")
    assert resp.status_code == 201
    assert resp.headers["x-custom"] == "framesafe"
    assert "NaN" not in resp.text
    assert resp.json() == {
        "rows": [
            {
                "id": 1,
                "score": 0.95,
                "limit": None,
                "ts": "2026-01-01T12:00:00+00:00",
            },
            {
                "id": 2,
                "score": None,
                "limit": None,
                "ts": None,
            },
        ],
        "extra": None,
    }

    assert client.get("/policy").json() == {
        "inf": "Infinity",
        "ts": 1767225600000,
    }

    with pytest.raises(ValueError, match="Non-finite float 'inf'"):
        client.get("/strict-inf")


def test_returning_response_bypasses_response_model_validation() -> None:
    app = FastAPI()

    @app.get("/bypassed", response_model=_StrictModel)
    def bypassed() -> FrameSafeResponse:
        # Returning a Response instance skips response_model validation.
        return FrameSafeResponse({"unvalidated_field": np.int64(42)})

    client = TestClient(app)
    resp = client.get("/bypassed")
    assert resp.status_code == 200
    assert resp.json() == {"unvalidated_field": 42}


def test_default_response_class_limitation_with_raw_dataframe() -> None:
    app = FastAPI(default_response_class=FrameSafeResponse)

    @app.get("/plain-dict")
    def plain_dict() -> dict[str, Any]:
        return {"ok": True}

    @app.get("/raw-df")
    def raw_df() -> Any:
        return pd.DataFrame({"a": [1, 2]})

    client = TestClient(app)
    assert client.get("/plain-dict").json() == {"ok": True}

    # FastAPI runs jsonable_encoder on raw return values before render() is called.
    with pytest.raises(ValueError):
        client.get("/raw-df")


def test_lazy_export_and_optional_dependency_import_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert LazyFrameSafeResponse is FrameSafeResponse

    real_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "fastapi" or name.startswith("fastapi."):
            raise ImportError("No module named 'fastapi'")
        return real_import(name, *args, **kwargs)

    saved_fastapi = sys.modules.pop("framesafe.integrations.fastapi", None)
    try:
        monkeypatch.setattr(builtins, "__import__", fake_import)
        import framesafe

        importlib.reload(framesafe)
        assert framesafe.dumps(np.array([1, 2])) == "[1, 2]"

        with pytest.raises(ImportError, match=r"pip install framesafe\[fastapi\]"):
            importlib.import_module("framesafe.integrations.fastapi")
    finally:
        if saved_fastapi is not None:
            sys.modules["framesafe.integrations.fastapi"] = saved_fastapi
