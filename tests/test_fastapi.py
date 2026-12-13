"""Tests for optional FastAPI integration."""

from __future__ import annotations

import builtins
import importlib
import logging
import sys
from typing import Any

import fastapi.routing as fastapi_routing
import numpy as np
import pandas as pd
import pytest
from fastapi import APIRouter, BackgroundTasks, Depends, FastAPI, Response
from fastapi.exceptions import ResponseValidationError
from fastapi.responses import PlainTextResponse
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from pydantic import BaseModel, ConfigDict, Field, StrictInt

from framesafe import JS_MAX_SAFE_INTEGER, SerializationPolicy
from framesafe import FrameSafeResponse as LazyFrameSafeResponse
from framesafe.exceptions import (
    MaxDepthExceededError,
    MaxObjectsExceededError,
    MaxOutputSizeExceededError,
    NonFiniteValueError,
    UnsafeIntegerError,
)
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

    # Uninstalled control app verifies native FastAPI routing semantics for
    # routes added to a child router after include_router().
    control_app = FastAPI()
    control_sub = APIRouter(prefix="/sub-control")

    @control_sub.get("/early")
    def control_early() -> dict[str, str]:
        return {"ok": "early"}

    control_app.include_router(control_sub)

    @control_sub.get("/late")
    def control_late() -> dict[str, str]:
        return {"ok": "late"}

    supports_late_child_routes = hasattr(fastapi_routing, "_IncludedRouter")
    control_late_resp = TestClient(control_app).get("/sub-control/late")
    assert control_late_resp.status_code == (200 if supports_late_child_routes else 404)

    assert client.get("/plain-response").text == "ok"
    assert client.get("/sub-after/nd").json() == [1, 2, 3]

    late_resp = client.get("/sub-after/late")
    if supports_late_child_routes:
        assert late_resp.status_code == 200
        assert late_resp.json() == [{"k": "v"}]
    else:
        assert late_resp.status_code == 404


def test_shared_router_policy_isolation_and_nested_routers() -> None:
    def get_tag() -> str:
        return "dep-ok"

    shared = APIRouter(prefix="/shared")
    nested = APIRouter(prefix="/nested")

    @nested.get("/data", status_code=201)
    def nested_data(response: Response, tag: str = Depends(get_tag)) -> Any:
        response.headers["X-Shared"] = "ok"
        return {
            "tag": tag,
            "inf": np.inf,
            "df": pd.DataFrame({"p": np.array([0.1], dtype=np.float32)}),
        }

    shared.include_router(nested)

    @shared.get("/vec")
    async def shared_vec() -> Any:
        return np.array([1, 2], dtype=np.int64)

    # Order A: install() before include_router()
    app_err = FastAPI()
    install(app_err, policy=SerializationPolicy(inf_mode="error"))
    app_err.include_router(shared)

    app_null = FastAPI()
    install(app_null, policy=SerializationPolicy(inf_mode="null"))
    app_null.include_router(shared)

    app_str = FastAPI()
    install(app_str, policy=SerializationPolicy(inf_mode="string"))
    app_str.include_router(shared)

    app_plain = FastAPI()
    app_plain.include_router(shared)

    # Shared router itself must never be mutated by parent installations.
    assert shared.route_class is APIRoute
    assert nested.route_class is APIRoute

    with pytest.raises(NonFiniteValueError):
        TestClient(app_err).get("/shared/nested/data")

    null_resp = TestClient(app_null).get("/shared/nested/data")
    assert null_resp.status_code == 201
    assert null_resp.headers["x-shared"] == "ok"
    assert null_resp.json() == {
        "tag": "dep-ok",
        "inf": None,
        "df": [{"p": 0.1}],
    }
    assert TestClient(app_null).get("/shared/vec").json() == [1, 2]

    str_resp = TestClient(app_str).get("/shared/nested/data")
    assert str_resp.status_code == 201
    assert str_resp.json()["inf"] == "Infinity"

    with pytest.raises(ValueError):
        TestClient(app_plain).get("/shared/vec")

    # Order B: include_router() before install() preserves per-app policy isolation too.
    app_before_err = FastAPI()
    app_before_err.include_router(shared)
    install(app_before_err, policy=SerializationPolicy(inf_mode="error"))

    app_before_null = FastAPI()
    app_before_null.include_router(shared)
    install(app_before_null, policy=SerializationPolicy(inf_mode="null"))

    with pytest.raises(NonFiniteValueError):
        TestClient(app_before_err).get("/shared/nested/data")
    assert TestClient(app_before_null).get("/shared/nested/data").json()["inf"] is None


def test_install_preserves_custom_route_class_and_dependencies() -> None:
    class _CustomHeaderRoute(APIRoute):
        def get_route_handler(self) -> Any:
            original_handler = super().get_route_handler()

            async def _handler(request: Any) -> Any:
                resp = await original_handler(request)
                resp.headers["X-Custom-Route"] = "preserved"
                return resp

            return _handler

    def resolve_source() -> str:
        return "model-v3"

    app = FastAPI()
    app.router.route_class = _CustomHeaderRoute

    @app.get(
        "/before-custom",
        status_code=202,
        response_model=_RowModel,
        response_model_exclude_none=True,
    )
    def before_custom(
        response: Response,
        source: str = Depends(resolve_source),
    ) -> Any:
        response.headers["X-Endpoint"] = source
        return {"id": np.int64(1), "score": np.float32(0.1), "extra_secret": None}

    install(app)

    @app.get("/after-custom")
    def after_custom(source: str = Depends(resolve_source)) -> Any:
        return {"source": source, "arr": np.array([1, 2], dtype=np.int64)}

    custom_sub = APIRouter(prefix="/custom-sub", route_class=_CustomHeaderRoute)

    @custom_sub.get("/df")
    def sub_df(source: str = Depends(resolve_source)) -> Any:
        return {
            "source": source,
            "rows": pd.DataFrame({"p": pd.Series([0.2], dtype="float32")}),
        }

    app.include_router(custom_sub)

    client = TestClient(app)

    r1 = client.get("/before-custom")
    assert r1.status_code == 202
    assert r1.headers["x-custom-route"] == "preserved"
    assert r1.headers["x-endpoint"] == "model-v3"
    assert r1.json() == {"id": 1, "score": 0.1}

    r2 = client.get("/after-custom")
    assert r2.status_code == 200
    assert r2.headers["x-custom-route"] == "preserved"
    assert r2.json() == {"source": "model-v3", "arr": [1, 2]}

    r3 = client.get("/custom-sub/df")
    assert r3.status_code == 200
    assert r3.headers["x-custom-route"] == "preserved"
    assert r3.json() == {"source": "model-v3", "rows": [{"p": 0.2}]}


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


def test_response_model_schema_interaction_with_js_safe_integers() -> None:
    class _IntFieldModel(BaseModel):
        tx_id: int

    class _BrowserSafeModel(BaseModel):
        tx_id: str | int

    class _StrictIntModel(BaseModel):
        tx_id: StrictInt

    unsafe = JS_MAX_SAFE_INTEGER + 5  # 9007199254740996

    app = FastAPI()
    install(app, policy=SerializationPolicy(js_safe_integers="stringify"))

    @app.get("/untyped")
    def untyped() -> Any:
        return {"tx_id": np.int64(unsafe)}

    @app.get("/lax-int", response_model=_IntFieldModel)
    def lax_int() -> Any:
        # Pydantic `int` coerces stringified "9007199254740996" back to int!
        return {"tx_id": np.int64(unsafe)}

    @app.get("/browser-safe", response_model=_BrowserSafeModel)
    def browser_safe() -> Any:
        return {"tx_id": np.int64(unsafe)}

    @app.get("/strict-int", response_model=_StrictIntModel)
    def strict_int() -> Any:
        return {"tx_id": np.int64(unsafe)}

    err_app = FastAPI()
    install(err_app, policy=SerializationPolicy(js_safe_integers="error"))

    @err_app.get("/typed-err", response_model=_IntFieldModel)
    def typed_err() -> Any:
        return {"tx_id": np.int64(unsafe)}

    client = TestClient(app)
    assert client.get("/untyped").json() == {"tx_id": str(unsafe)}
    assert client.get("/lax-int").json() == {"tx_id": unsafe}
    assert client.get("/browser-safe").json() == {"tx_id": str(unsafe)}
    with pytest.raises(ResponseValidationError):
        client.get("/strict-int")

    with pytest.raises(UnsafeIntegerError):
        TestClient(err_app).get("/typed-err")


def test_typed_and_untyped_resource_limits_and_background_tasks() -> None:
    class _FilteredModel(BaseModel):
        id: int
        note: str | None = None
        huge_secret: str | None = None

    class _DeepNode(BaseModel):
        child: _DeepNode | None = None

    bg_events: list[str] = []

    def _record_bg(label: str) -> None:
        bg_events.append(label)

    app = FastAPI()
    install(
        app,
        policy=SerializationPolicy(
            max_depth=3,
            max_objects=8,
            max_output_bytes=64,
        ),
    )

    @app.get(
        "/typed-filtered-ok",
        response_model=_FilteredModel,
        response_model_exclude={"huge_secret"},
        response_model_exclude_none=True,
    )
    def typed_filtered_ok(background_tasks: BackgroundTasks) -> Any:
        background_tasks.add_task(_record_bg, "installed-bg")
        return {"id": np.int64(1), "huge_secret": "x" * 200}

    @app.get("/typed-too-big", response_model=_FilteredModel)
    def typed_too_big() -> Any:
        return _FilteredModel(id=1, note="x" * 120)

    @app.get("/typed-too-many", response_model=list[int])
    def typed_too_many() -> Any:
        return list(range(20))

    @app.get("/typed-too-deep", response_model=_DeepNode)
    def typed_too_deep() -> Any:
        return _DeepNode(child=_DeepNode(child=_DeepNode(child=_DeepNode())))

    @app.get("/untyped-too-deep")
    def untyped_too_deep() -> Any:
        return [[[[1]]]]

    @app.get("/direct-bg")
    def direct_bg() -> FrameSafeResponse:
        bg = BackgroundTasks()
        bg.add_task(_record_bg, "direct-bg")
        return FrameSafeResponse({"ok": np.bool_(True)}, background=bg)

    client = TestClient(app)

    ok_resp = client.get("/typed-filtered-ok")
    assert ok_resp.status_code == 200
    assert ok_resp.json() == {"id": 1}

    with pytest.raises(MaxOutputSizeExceededError):
        client.get("/typed-too-big")
    with pytest.raises(MaxObjectsExceededError):
        client.get("/typed-too-many")
    with pytest.raises(MaxDepthExceededError):
        client.get("/typed-too-deep")
    with pytest.raises(MaxDepthExceededError):
        client.get("/untyped-too-deep")

    assert client.get("/direct-bg").json() == {"ok": True}
    assert bg_events == ["installed-bg", "direct-bg"]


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
