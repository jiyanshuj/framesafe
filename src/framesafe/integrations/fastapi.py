"""Optional FastAPI integration for FrameSafe."""

from __future__ import annotations

import asyncio
import contextvars
import dataclasses
import functools
import inspect
import logging
import math
import threading
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from enum import Enum
from pathlib import PurePath
from typing import Any, TypeVar
from uuid import UUID

import numpy as np
import pandas as pd

try:
    import fastapi.routing as _fastapi_routing
    from fastapi import APIRouter, FastAPI
    from fastapi.responses import JSONResponse
    from fastapi.routing import APIRoute, request_response
    from starlette.responses import Response
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "FastAPI is required to use framesafe.integrations.fastapi. "
        "Install it with: pip install framesafe[fastapi]"
    ) from exc

from ..config import (
    JS_MAX_SAFE_INTEGER,
    InfinityMode,
    SerializationPolicy,
    get_registered_types,
)
from ..exceptions import (
    FrameSafeError,
    MaxDepthExceededError,
    MaxObjectsExceededError,
    MaxOutputSizeExceededError,
)
from ..serializer import dumps, serialize

_RouterTargetT = TypeVar("_RouterTargetT", bound=FastAPI | APIRouter)
_request_conversion_counter: contextvars.ContextVar[list[int] | None] = (
    contextvars.ContextVar("framesafe_request_conversions", default=None)
)
_returned_raw_response: contextvars.ContextVar[list[bool] | None] = (
    contextvars.ContextVar("framesafe_returned_raw_response", default=None)
)
_default_logger = logging.getLogger("framesafe.fastapi")


def _record_request_conversion() -> None:
    """Increment the per-request conversion counter when middleware is active."""
    counter = _request_conversion_counter.get()
    if counter is not None:
        counter[0] += 1


@dataclass(frozen=True, slots=True)
class RouteConversionMetric:
    """Privacy-safe per-route conversion metric emitted by :class:`FrameSafeMiddleware`.

    Contains route metadata and conversion counts only; raw request or response
    payload values are never stored or logged.
    """

    method: str
    route: str
    conversions: int
    total_conversions: int
    status_code: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return metric fields as a JSON-compatible dictionary."""
        return {
            "method": self.method,
            "route": self.route,
            "conversions": self.conversions,
            "total_conversions": self.total_conversions,
            "status_code": self.status_code,
        }


class FrameSafeMiddleware:
    """ASGI middleware counting FrameSafe conversions per route without logging values.

    Counts conversions triggered by :func:`install` and :class:`FrameSafeResponse`,
    logs structured summary metadata (route template, HTTP method, conversion
    counts, status code) with zero raw payload values, and optionally forwards
    :class:`RouteConversionMetric` events to a callback.
    """

    def __init__(
        self,
        app: Any,
        *,
        callback: Callable[[RouteConversionMetric], Any] | None = None,
        logger: logging.Logger | None = None,
        log_level: int = logging.INFO,
        counts: dict[str, int] | None = None,
        log_zero_conversions: bool = False,
    ) -> None:
        self.app = app
        self.callback = callback
        self.logger = logger if logger is not None else _default_logger
        self.log_level = log_level
        self.counts: dict[str, int] = counts if counts is not None else {}
        self.log_zero_conversions = log_zero_conversions
        self._lock = threading.Lock()

    async def __call__(
        self,
        scope: dict[str, Any],
        receive: Any,
        send: Any,
    ) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        status_holder: list[int | None] = [None]
        token = _request_conversion_counter.set([0])

        async def _send_wrapper(message: dict[str, Any]) -> None:
            if message.get("type") == "http.response.start":
                raw_status = message.get("status")
                if isinstance(raw_status, int):
                    status_holder[0] = raw_status
            await send(message)

        try:
            await self.app(scope, receive, _send_wrapper)
        finally:
            counter = _request_conversion_counter.get()
            _request_conversion_counter.reset(token)

            req_conversions = counter[0] if counter is not None else 0
            method = str(scope.get("method", "HTTP"))
            route_obj = scope.get("route")
            route_path = getattr(route_obj, "path", None) or str(scope.get("path", "/"))
            route_key = f"{method} {route_path}"

            with self._lock:
                if req_conversions > 0:
                    self.counts[route_key] = (
                        self.counts.get(route_key, 0) + req_conversions
                    )
                total = self.counts.get(route_key, 0)

            if req_conversions > 0 or self.log_zero_conversions:
                self.logger.log(
                    self.log_level,
                    "framesafe route=%s method=%s conversions=%d "
                    "total_conversions=%d status_code=%s",
                    route_path,
                    method,
                    req_conversions,
                    total,
                    status_holder[0],
                )
                if self.callback is not None:
                    metric = RouteConversionMetric(
                        method=method,
                        route=route_path,
                        conversions=req_conversions,
                        total_conversions=total,
                        status_code=status_holder[0],
                    )
                    maybe_awaitable = self.callback(metric)
                    if inspect.isawaitable(maybe_awaitable):
                        await maybe_awaitable


class FrameSafeResponse(JSONResponse):
    """FastAPI ``JSONResponse`` subclass using FrameSafe strict serialization.

    Returning a ``FrameSafeResponse`` instance directly from an endpoint ensures
    that DataFrames, NumPy objects, ``NaN``, ``NaT``, ``pd.NA``, and ``inf`` are
    serialized cleanly without passing through FastAPI's ``jsonable_encoder``.

    Important:
        * Returning a ``Response`` instance directly bypasses FastAPI's
          ``response_model`` validation, response filtering, and OpenAPI schema
          enforcement.
        * Setting ``default_response_class=FrameSafeResponse`` on ``FastAPI(...)``
          or ``response_class=FrameSafeResponse`` on a route does **not** invoke
          FrameSafe conversion on raw return values—FastAPI runs
          ``serialize_response`` / ``jsonable_encoder`` before calling
          ``FrameSafeResponse.render()``. Use :func:`install` for automatic
          endpoint conversion that preserves ``response_model`` validation.
    """

    def __init__(
        self,
        content: Any,
        status_code: int = 200,
        headers: dict[str, str] | None = None,
        media_type: str | None = None,
        background: Any = None,
        *,
        policy: SerializationPolicy | None = None,
        inf_mode: InfinityMode | None = None,
    ) -> None:
        self.policy = policy
        self.inf_mode = inf_mode
        super().__init__(
            content=content,
            status_code=status_code,
            headers=headers,
            media_type=media_type,
            background=background,
        )

    def render(self, content: Any) -> bytes:
        rendered = dumps(
            content,
            policy=self.policy,
            inf_mode=self.inf_mode,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        _record_request_conversion()
        return rendered


def _has_registered_handler(value: Any, policy: SerializationPolicy) -> bool:
    """Return True if a custom type handler applies to ``value``."""
    handlers = policy.type_handlers or {}
    for cls in type(value).__mro__:
        if cls in handlers:
            return True
    global_handlers = get_registered_types()
    if global_handlers:
        for cls in type(value).__mro__:
            if cls in global_handlers:
                return True
    return False


def _needs_framesafe_conversion(
    value: Any,
    policy: SerializationPolicy,
    *,
    _seen: set[int] | None = None,
    _depth: int = 0,
) -> bool:
    """Return True if ``value`` needs FrameSafe normalization before ``response_model``.

    Leaving plain Pydantic ``BaseModel`` or ORM instances untouched preserves
    ``response_model_exclude_unset``, ``response_model_by_alias``, and
    ``from_attributes`` behavior while ensuring Pandas, NumPy, non-finite floats,
    and policy-governed types still go through FrameSafe before validation.
    """
    if value is None or isinstance(value, (bool, str)):
        return False
    if isinstance(value, int):
        return policy.js_safe_integers != "allow" and abs(value) > JS_MAX_SAFE_INTEGER
    if isinstance(value, float):
        return not math.isfinite(value)
    if (
        isinstance(
            value,
            (
                pd.DataFrame,
                pd.Series,
                pd.Index,
                pd.Timestamp,
                pd.Timedelta,
                np.ndarray,
                np.generic,
            ),
        )
        or value is pd.NA
        or value is pd.NaT
    ):
        return True
    if _has_registered_handler(value, policy):
        return True
    if isinstance(
        value,
        (set, frozenset, bytes, bytearray, Decimal, Enum, UUID, PurePath),
    ):
        return True
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return True

    if isinstance(value, (dict, list, tuple)):
        seen = _seen if _seen is not None else set()
        obj_id = id(value)
        if obj_id in seen or _depth >= policy.max_depth:
            return True
        seen.add(obj_id)
        try:
            if isinstance(value, dict):
                for key, item in value.items():
                    if not isinstance(key, str) or _needs_framesafe_conversion(
                        item, policy, _seen=seen, _depth=_depth + 1
                    ):
                        return True
                return False
            return any(
                _needs_framesafe_conversion(item, policy, _seen=seen, _depth=_depth + 1)
                for item in value
            )
        finally:
            seen.remove(obj_id)

    return False


def _enforce_typed_limits(
    value: Any,
    policy: SerializationPolicy,
) -> None:
    """Enforce ``max_depth`` and ``max_objects`` for pre-validated typed outputs."""
    count = 0
    seen: set[int] = set()

    def _walk(node: Any, depth: int, path: str) -> None:
        nonlocal count
        count += 1
        if policy.max_objects is not None and count > policy.max_objects:
            raise MaxObjectsExceededError(policy.max_objects, path)

        if node is None or isinstance(node, (bool, int, float, str)):
            return

        if isinstance(node, (dict, list, tuple, set, frozenset)):
            if depth + 1 > policy.max_depth:
                raise MaxDepthExceededError(policy.max_depth, path)
            obj_id = id(node)
            if obj_id in seen:
                raise FrameSafeError(f"Circular reference detected at {path}.")
            seen.add(obj_id)
            try:
                if isinstance(node, dict):
                    for k, v in node.items():
                        _walk(v, depth + 1, f"{path}[{k!r}]")
                else:
                    for idx, item in enumerate(node):
                        _walk(item, depth + 1, f"{path}[{idx}]")
            finally:
                seen.remove(obj_id)
            return

        if dataclasses.is_dataclass(node) and not isinstance(node, type):
            if depth + 1 > policy.max_depth:
                raise MaxDepthExceededError(policy.max_depth, path)
            obj_id = id(node)
            if obj_id in seen:
                raise FrameSafeError(f"Circular reference detected at {path}.")
            seen.add(obj_id)
            try:
                for f in dataclasses.fields(node):
                    _walk(getattr(node, f.name), depth + 1, f"{path}.{f.name}")
            finally:
                seen.remove(obj_id)
            return

        model_fields = getattr(type(node), "model_fields", None)
        if model_fields is not None and hasattr(node, "model_dump"):
            if depth + 1 > policy.max_depth:
                raise MaxDepthExceededError(policy.max_depth, path)
            obj_id = id(node)
            if obj_id in seen:
                raise FrameSafeError(f"Circular reference detected at {path}.")
            seen.add(obj_id)
            try:
                for field_name in model_fields:
                    _walk(getattr(node, field_name), depth + 1, f"{path}.{field_name}")
                extra_fields = getattr(node, "model_extra", None)
                if isinstance(extra_fields, dict):
                    for k, v in extra_fields.items():
                        _walk(v, depth + 1, f"{path}[{k!r}]")
            finally:
                seen.remove(obj_id)

    _walk(value, 0, "$")


def _convert_endpoint_result(
    result: Any,
    *,
    has_structured_response_model: bool,
    policy: SerializationPolicy,
) -> Any:
    """Convert non-Response endpoint return values according to FrameSafe policy."""
    if isinstance(result, Response):
        flag = _returned_raw_response.get()
        if flag is not None:
            flag[0] = True
        return result
    if has_structured_response_model and not _needs_framesafe_conversion(
        result, policy
    ):
        _enforce_typed_limits(result, policy)
        return result
    converted = serialize(result, policy=policy)
    if not has_structured_response_model and policy.max_output_bytes is not None:
        dumps(converted, policy=policy, ensure_ascii=False, separators=(",", ":"))
    _record_request_conversion()
    return converted


def _wrap_handler_output_limit(
    handler: Callable[..., Any],
    policy: SerializationPolicy,
) -> Callable[..., Any]:
    """Enforce ``max_output_bytes`` on post-validation FastAPI response bodies."""
    if policy.max_output_bytes is None:
        return handler

    @functools.wraps(handler)
    async def _bounded_handler(request: Any) -> Any:
        flag = [False]
        token = _returned_raw_response.set(flag)
        try:
            response = await handler(request)
        finally:
            _returned_raw_response.reset(token)

        if not flag[0] and policy.max_output_bytes is not None:
            body = getattr(response, "body", None)
            if (
                isinstance(body, (bytes, bytearray))
                and len(body) > policy.max_output_bytes
            ):
                raise MaxOutputSizeExceededError(len(body), policy.max_output_bytes)
        return response

    return _bounded_handler


def _has_structured_response_model(route: APIRoute) -> bool:
    """Return True if the route declares a typed response model beyond Any/object."""
    if getattr(route, "response_field", None) is None:
        return False
    response_model = getattr(route, "response_model", None)
    return response_model not in (None, Any, object, "Any", "object")


def _is_generator_endpoint(call: Callable[..., Any]) -> bool:
    """Return True if ``call`` is a sync or async generator function."""
    return inspect.isgeneratorfunction(call) or inspect.isasyncgenfunction(call)


def _is_async_endpoint(call: Callable[..., Any]) -> bool:
    """Return True if ``call`` is an async function or async callable object."""
    target: Any = call
    while isinstance(target, functools.partial):
        target = target.func
    if inspect.iscoroutinefunction(target) or asyncio.iscoroutinefunction(target):
        return True
    if not callable(call):
        return False
    for cls in type(target).__mro__:
        call_attr = cls.__dict__.get("__call__")
        if call_attr is not None:
            return inspect.iscoroutinefunction(call_attr) or (
                asyncio.iscoroutinefunction(call_attr)
            )
    return False


def _wrap_endpoint_call(
    call: Callable[..., Any],
    *,
    has_structured_response_model: bool,
    policy: SerializationPolicy,
) -> Callable[..., Any]:
    """Wrap an endpoint callable so its return value passes through FrameSafe."""
    orig_call: Callable[..., Any] = getattr(call, "__framesafe_orig__", call)
    if _is_generator_endpoint(orig_call):
        return orig_call

    if _is_async_endpoint(orig_call):

        @functools.wraps(orig_call)
        async def _async_wrapper(*args: Any, **kwargs: Any) -> Any:
            result = await orig_call(*args, **kwargs)
            return _convert_endpoint_result(
                result,
                has_structured_response_model=has_structured_response_model,
                policy=policy,
            )

        wrapper: Callable[..., Any] = _async_wrapper
    else:

        @functools.wraps(orig_call)
        def _sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            result = orig_call(*args, **kwargs)
            return _convert_endpoint_result(
                result,
                has_structured_response_model=has_structured_response_model,
                policy=policy,
            )

        wrapper = _sync_wrapper

    wrapper.__framesafe_orig__ = orig_call  # type: ignore[attr-defined]
    return wrapper


def _resolve_effective_route(route: APIRoute) -> Any:
    """Return active effective route context during included-router construction."""
    ctx_var = getattr(_fastapi_routing, "_effective_route_context_var", None)
    if ctx_var is not None:
        effective = ctx_var.get()
        if (
            effective is not None
            and getattr(effective, "original_route", None) is route
        ):
            return effective
    return route


def _wrap_route_dependant(route: Any, policy: SerializationPolicy) -> None:
    """Attach FrameSafe conversion to ``route.dependant.call``."""
    call = getattr(route.dependant, "call", None)
    if call is None:
        return
    route.dependant.call = _wrap_endpoint_call(
        call,
        has_structured_response_model=_has_structured_response_model(route),
        policy=policy,
    )


def _attach_route_handler(route: APIRoute, policy: SerializationPolicy) -> None:
    """Ensure ``route.get_route_handler()`` wraps the active dependant."""
    orig_get_handler = getattr(
        route.get_route_handler, "__framesafe_orig_handler__", route.get_route_handler
    )

    def _get_route_handler_with_framesafe() -> Callable[..., Any]:
        target = _resolve_effective_route(route)
        _wrap_route_dependant(target, policy)
        return _wrap_handler_output_limit(orig_get_handler(), policy)

    _get_route_handler_with_framesafe.__framesafe_orig_handler__ = orig_get_handler  # type: ignore[attr-defined]
    route.get_route_handler = _get_route_handler_with_framesafe  # type: ignore[method-assign]


def _make_framesafe_route_class(
    base_route_class: type[APIRoute],
    policy: SerializationPolicy,
) -> type[APIRoute]:
    """Create a route subclass scoped to a specific FastAPI/APIRouter instance."""
    base_cls: type[APIRoute] = getattr(
        base_route_class, "__framesafe_base__", base_route_class
    )

    class _FrameSafeAPIRoute(base_cls):  # type: ignore[valid-type, misc]
        __framesafe_base__ = base_cls

        def get_route_handler(self) -> Callable[..., Any]:
            target = _resolve_effective_route(self)
            _wrap_route_dependant(target, policy)
            return _wrap_handler_output_limit(super().get_route_handler(), policy)

    _FrameSafeAPIRoute.__name__ = base_cls.__name__
    _FrameSafeAPIRoute.__qualname__ = base_cls.__qualname__
    return _FrameSafeAPIRoute


def _wrap_effective_context(ctx: Any, policy: SerializationPolicy) -> None:
    """Attach FrameSafe conversion to a FastAPI ``_EffectiveRouteContext``."""
    if ctx is None or not isinstance(getattr(ctx, "original_route", None), APIRoute):
        return
    if getattr(ctx, "_framesafe_policy", None) is policy:
        return
    ctx._framesafe_policy = policy
    _wrap_route_dependant(ctx, policy)
    ctx_var = getattr(_fastapi_routing, "_effective_route_context_var", None)
    if ctx_var is not None:
        token = ctx_var.set(ctx)
        try:
            ctx.app = request_response(ctx.original_route.get_route_handler())
        finally:
            ctx_var.reset(token)


def _attach_included_router_wrapper(
    included_router: Any,
    policy: SerializationPolicy,
) -> None:
    """Wrap an ``_IncludedRouter`` entry without mutating the source child router."""
    orig_build = getattr(
        included_router._build_effective_context,
        "__framesafe_orig_build__",
        included_router._build_effective_context,
    )

    def _build_with_framesafe(route: Any) -> Any:
        ctx = orig_build(route)
        _wrap_effective_context(ctx, policy)
        return ctx

    _build_with_framesafe.__framesafe_orig_build__ = orig_build  # type: ignore[attr-defined]
    included_router._build_effective_context = _build_with_framesafe

    orig_candidates = getattr(
        included_router.effective_candidates,
        "__framesafe_orig_candidates__",
        included_router.effective_candidates,
    )

    def _candidates_with_framesafe() -> Any:
        candidates = orig_candidates()
        for candidate in candidates:
            if hasattr(candidate, "original_router") and hasattr(
                candidate, "_build_effective_context"
            ):
                _attach_included_router_wrapper(candidate, policy)
        return candidates

    _candidates_with_framesafe.__framesafe_orig_candidates__ = orig_candidates  # type: ignore[attr-defined]
    included_router.effective_candidates = _candidates_with_framesafe

    if hasattr(included_router, "effective_low_priority_routes"):
        orig_low = getattr(
            included_router.effective_low_priority_routes,
            "__framesafe_orig_low__",
            included_router.effective_low_priority_routes,
        )

        def _low_with_framesafe() -> Any:
            routes = orig_low()
            for item in routes:
                _wrap_effective_context(item, policy)
            return routes

        _low_with_framesafe.__framesafe_orig_low__ = orig_low  # type: ignore[attr-defined]
        included_router.effective_low_priority_routes = _low_with_framesafe

    if hasattr(included_router, "_effective_candidates_version"):
        included_router._effective_candidates_version = None
    if hasattr(included_router, "_effective_low_priority_routes_version"):
        included_router._effective_low_priority_routes_version = None


def _install_on_route_entry(route: Any, policy: SerializationPolicy) -> None:
    """Attach FrameSafe conversion to a direct ``APIRoute`` or ``_IncludedRouter``."""
    if isinstance(route, APIRoute):
        _attach_route_handler(route, policy)
        route.app = request_response(route.get_route_handler())
    elif hasattr(route, "original_router") and hasattr(
        route, "_build_effective_context"
    ):
        _attach_included_router_wrapper(route, policy)


def _install_on_router(
    router: APIRouter,
    policy: SerializationPolicy,
) -> None:
    """Configure FrameSafe conversion on ``router`` without mutating child routers."""
    router.route_class = _make_framesafe_route_class(router.route_class, policy)

    route_lists: list[Any] = [router.routes]
    low_priority = getattr(router, "_low_priority_routes", None)
    if low_priority:
        route_lists.append(low_priority)

    for route_list in route_lists:
        for route in route_list:
            _install_on_route_entry(route, policy)

    mark_changed = getattr(router, "_mark_routes_changed", None)
    if callable(mark_changed):
        mark_changed()

    orig_include = getattr(
        router.include_router, "__framesafe_orig__", router.include_router
    )

    @functools.wraps(orig_include)
    def _include_router_with_framesafe(
        sub_router: APIRouter,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        prev_ids = {id(r) for r in router.routes}
        prev_low_ids = {id(r) for r in getattr(router, "_low_priority_routes", ())}
        result = orig_include(sub_router, *args, **kwargs)
        for route in router.routes:
            if id(route) not in prev_ids:
                _install_on_route_entry(route, policy)
        for route in getattr(router, "_low_priority_routes", ()):
            if id(route) not in prev_low_ids:
                _install_on_route_entry(route, policy)
        if callable(mark_changed):
            mark_changed()
        return result

    _include_router_with_framesafe.__framesafe_orig__ = orig_include  # type: ignore[attr-defined]
    router.include_router = _include_router_with_framesafe  # type: ignore[method-assign]


def install(
    app: _RouterTargetT,
    policy: SerializationPolicy | None = None,
    *,
    enable_metrics: bool = False,
    metrics_callback: Callable[[RouteConversionMetric], Any] | None = None,
    metrics_logger: logging.Logger | None = None,
    metrics_counts: dict[str, int] | None = None,
) -> _RouterTargetT:
    """Install automatic FrameSafe response serialization on a FastAPI app or router.

    After calling ``install(app, policy=...)``, endpoints attached to ``app`` (or
    included via ``app.include_router(...)``) can directly return Pandas
    DataFrames, Series, Indexes, NumPy arrays/scalars, or nested Python
    structures containing them without wrapping in ``FrameSafeResponse``.

    Notes:
        * Only routes registered on (or included into) this ``app`` / ``router``
          instance are configured; shared child ``APIRouter`` instances and
          global FastAPI/Starlette classes are never mutated.
        * FastAPI preserves its native ``include_router()`` semantics across
          versions: older FastAPI releases (such as ``0.100.x``) snapshot a
          child router's routes when ``include_router()`` is called, whereas
          newer FastAPI releases resolve routes added to an included child
          router later dynamically.
        * ``response_model`` validation, response filtering (``include``,
          ``exclude``, ``exclude_none``, ``exclude_unset``, ``by_alias``), and
          ORM ``from_attributes`` continue to work normally.
        * Endpoints returning a Starlette/FastAPI ``Response`` instance directly
          bypass automatic conversion.
        * Pass ``enable_metrics=True`` or ``metrics_callback=...`` to attach
          :class:`FrameSafeMiddleware` (no raw payload values logged).
    """
    resolved_policy = policy if policy is not None else SerializationPolicy()
    target_router = app.router if isinstance(app, FastAPI) else app
    if not isinstance(target_router, APIRouter):
        raise TypeError(
            "install() expects a FastAPI application or APIRouter instance, "
            f"got {type(app).__name__}."
        )
    _install_on_router(target_router, resolved_policy)
    wants_metrics = (
        enable_metrics
        or metrics_callback is not None
        or metrics_logger is not None
        or metrics_counts is not None
    )
    if wants_metrics:
        if not isinstance(app, FastAPI):
            raise ValueError(
                "Metrics middleware can only be attached to a FastAPI application, "
                "not a standalone APIRouter."
            )
        if not getattr(app, "_framesafe_metrics_installed", False):
            app.add_middleware(
                FrameSafeMiddleware,
                callback=metrics_callback,
                logger=metrics_logger,
                counts=metrics_counts,
            )
            app._framesafe_metrics_installed = True  # type: ignore[attr-defined]
    return app


__all__ = [
    "FrameSafeMiddleware",
    "FrameSafeResponse",
    "RouteConversionMetric",
    "install",
]
