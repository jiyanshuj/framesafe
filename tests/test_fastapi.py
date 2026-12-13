"""Tests for optional FastAPI integration."""

from __future__ import annotations

import builtins
import importlib
import logging
import sys
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi import APIRouter, FastAPI, Response
from fastapi.exceptions import ResponseValidationError
from fastapi.responses import PlainTextResponse
from fastapi.testclient import TestClient
from pydantic import BaseModel, ConfigDict, Field

from framesafe import FrameSafeResponse as LazyFrameSafeResponse
from framesafe import SerializationPolicy
from framesafe.exceptions import MaxOutputSizeExceededError, NonFiniteValueError
from framesafe.integrations.fastapi import (
    FrameSafeMiddleware,
    FrameSafeResponse,
    RouteConversionMetric,
    install,
)


class _StrictModel(BaseModel):
    expected_only: int


class _RowModel(BaseModel):
    id: int
    score: float | None = None
    extra_secret: str | None = None


class _AliasedModel(BaseModel):
    model_config = ConfigDict(populate_by_name=True, from_attributes=True)

    user_name: str = Field(alias="userName")
    optional_note: str | None = None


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

    # Without install(), FastAPI runs its built-in encoder before render():
    # older versions raise ValueError; newer versions return a non-record shape.
    try:
        resp = client.get("/raw-df")
    except ValueError:
        pass
    else:
        assert resp.json() != [{"a": 1}, {"a": 2}]


def test_install_routes_before_and_after_and_included_routers() -> None:
    app = FastAPI()

    @app.get("/before-df")
    def before_df() -> Any:
        return pd.DataFrame(
            {
                "id": [np.int64(1), np.int64(2)],
                "score": pd.Series([0.1, np.nan], dtype="float32"),
            }
        )

    sub_before = APIRouter(prefix="/sub-before")

    @sub_before.get("/arr")
    async def sub_before_arr() -> Any:
        return {"arr": np.array([0.1, 0.2], dtype=np.float32), "inf": np.inf}

    app.include_router(sub_before)

    returned = install(app)
    assert returned is app

    @app.get("/after-mixed", status_code=201)
    async def after_mixed(response: Response) -> Any:
        response.headers["X-FrameSafe"] = "installed"
        return {
            "df": pd.DataFrame({"x": [1, 2]}),
            "vec": np.array([10, 20], dtype=np.int64),
            "ts": pd.Timestamp("2026-01-01T00:00:00Z"),
        }

    @app.get("/plain-response")
    def plain_response() -> PlainTextResponse:
        return PlainTextResponse("ok")

    sub_after = APIRouter(prefix="/sub-after")

    @sub_after.get("/nd")
    def sub_after_nd() -> Any:
        return np.array([1, 2, 3], dtype=np.int64)

    app.include_router(sub_after)

    @sub_after.get("/late")
    def sub_after_late() -> Any:
        return pd.DataFrame({"k": ["v"]})

    client = TestClient(app)

    resp_df = client.get("/before-df")
    assert resp_df.status_code == 200
    assert resp_df.json() == [{"id": 1, "score": 0.1}, {"id": 2, "score": None}]

    resp_sub_before = client.get("/sub-before/arr")
    assert resp_sub_before.status_code == 200
    assert resp_sub_before.json() == {"arr": [0.1, 0.2], "inf": None}

    resp_after = client.get("/after-mixed")
    assert resp_after.status_code == 201
    assert resp_after.headers["x-framesafe"] == "installed"
    assert resp_after.json() == {
        "df": [{"x": 1}, {"x": 2}],
        "vec": [10, 20],
        "ts": "2026-01-01T00:00:00+00:00",
    }

    assert client.get("/plain-response").text == "ok"
    assert client.get("/sub-after/nd").json() == [1, 2, 3]
    assert client.get("/sub-after/late").json() == [{"k": "v"}]


def test_install_preserves_response_model_validation_and_filtering() -> None:
    app = FastAPI()
    install(app)

    @app.get(
        "/validated-rows",
        response_model=list[_RowModel],
        response_model_exclude={"__all__": {"extra_secret"}},
        response_model_exclude_none=True,
    )
    def validated_rows() -> Any:
        return pd.DataFrame(
            {
                "id": [np.int64(1), np.int64(2)],
                "score": pd.Series([0.1, np.nan], dtype="float32"),
                "extra_secret": ["s1", "s2"],
            }
        )

    @app.get(
        "/validated-single",
        response_model=_RowModel,
        response_model_exclude={"extra_secret"},
        response_model_exclude_none=True,
    )
    def validated_single() -> Any:
        return {"id": np.int64(7), "score": np.float32(0.2), "extra_secret": "hide"}

    @app.get("/invalid-rows", response_model=list[_RowModel])
    def invalid_rows() -> Any:
        return pd.DataFrame({"wrong_column": [1]})

    @app.get(
        "/pydantic-unset-and-alias",
        response_model=_AliasedModel,
        response_model_exclude_unset=True,
        response_model_by_alias=True,
    )
    def pydantic_unset_and_alias() -> _AliasedModel:
        return _AliasedModel(userName="Alice")

    class _OrmRow:
        def __init__(self, user_name: str, optional_note: str) -> None:
            self.user_name = user_name
            self.optional_note = optional_note

    @app.get("/orm-from-attributes", response_model=_AliasedModel)
    def orm_from_attributes() -> Any:
        return _OrmRow("Bob", "present")

    client = TestClient(app)

    ok_resp = client.get("/validated-rows")
    assert ok_resp.status_code == 200
    assert ok_resp.json() == [{"id": 1, "score": 0.1}, {"id": 2}]

    single_resp = client.get("/validated-single")
    assert single_resp.status_code == 200
    assert single_resp.json() == {"id": 7, "score": 0.2}

    with pytest.raises(ResponseValidationError):
        client.get("/invalid-rows")

    alias_resp = client.get("/pydantic-unset-and-alias")
    assert alias_resp.status_code == 200
    assert alias_resp.json() == {"userName": "Alice"}

    orm_resp = client.get("/orm-from-attributes")
    assert orm_resp.status_code == 200
    assert orm_resp.json() == {"userName": "Bob", "optional_note": "present"}


def test_install_policy_isolation_and_reinstall() -> None:
    strict_app = FastAPI()
    other_app = FastAPI()

    install(
        strict_app, policy=SerializationPolicy(inf_mode="error", max_output_bytes=64)
    )

    @strict_app.get("/inf")
    def strict_inf() -> Any:
        return {"v": np.inf}

    @strict_app.get("/too-big")
    def strict_too_big() -> Any:
        return {"payload": "x" * 200}

    # Re-install with a relaxed policy updates routes without double-wrapping.
    relaxed_app = FastAPI()

    @relaxed_app.get("/big")
    def relaxed_big() -> Any:
        return {"v": np.float32(0.2)}

    install(relaxed_app, policy=SerializationPolicy(max_output_bytes=4))
    install(relaxed_app, policy=SerializationPolicy(js_safe_integers="stringify"))

    @other_app.get("/raw-np")
    def other_raw_np() -> Any:
        return {"val": np.float32(0.1)}

    strict_client = TestClient(strict_app)
    with pytest.raises(NonFiniteValueError):
        strict_client.get("/inf")
    with pytest.raises(MaxOutputSizeExceededError):
        strict_client.get("/too-big")

    assert TestClient(relaxed_app).get("/big").json() == {"v": 0.2}

    # Uninstalled FastAPI app is untouched (no global monkey-patching).
    with pytest.raises(ValueError):
        TestClient(other_app).get("/raw-np")


def test_fastapi_metrics_middleware_counts_logs_and_privacy(
    caplog: pytest.LogCaptureFixture,
) -> None:
    events: list[RouteConversionMetric] = []
    shared_counts: dict[str, int] = {}

    app = FastAPI()
    install(
        app,
        enable_metrics=True,
        metrics_callback=events.append,
        metrics_counts=shared_counts,
    )

    @app.get("/items/{item_id}")
    def get_item(item_id: int) -> Any:
        return pd.DataFrame(
            {
                "item_id": [np.int64(item_id)],
                "secret_token": ["SENSITIVE_SECRET_VALUE"],
            }
        )

    @app.get("/async-manual")
    async def async_manual() -> FrameSafeResponse:
        return FrameSafeResponse({"secret_val": np.array([123456])})

    @app.get("/health")
    def health() -> PlainTextResponse:
        return PlainTextResponse("healthy")

    client = TestClient(app)
    with caplog.at_level(logging.INFO, logger="framesafe.fastapi"):
        assert client.get("/items/101").status_code == 200
        assert client.get("/items/202").status_code == 200
        assert client.get("/async-manual").status_code == 200
        assert client.get("/health").text == "healthy"

    assert shared_counts == {
        "GET /items/{item_id}": 2,
        "GET /async-manual": 1,
    }
    assert len(events) == 3
    assert events[0].route == "/items/{item_id}"
    assert events[0].conversions == 1
    assert events[0].total_conversions == 1
    assert events[1].route == "/items/{item_id}"
    assert events[1].total_conversions == 2
    assert events[1].status_code == 200
    assert events[2].route == "/async-manual"

    # Logs and metric objects never contain raw response payload values.
    log_text = caplog.text
    assert "route=/items/{item_id}" in log_text
    assert "SENSITIVE_SECRET_VALUE" not in log_text
    assert "123456" not in log_text

    # Direct add_middleware usage without enable_metrics in install() also works.
    direct_events: list[RouteConversionMetric] = []
    direct_app = FastAPI()
    direct_app.add_middleware(FrameSafeMiddleware, callback=direct_events.append)

    @direct_app.get("/manual")
    def manual_only() -> FrameSafeResponse:
        return FrameSafeResponse({"arr": np.array([1, 2])})

    assert TestClient(direct_app).get("/manual").json() == {"arr": [1, 2]}
    assert len(direct_events) == 1
    assert direct_events[0].route == "/manual"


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
