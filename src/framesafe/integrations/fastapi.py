"""Optional FastAPI integration for FrameSafe."""

from __future__ import annotations

import asyncio
import dataclasses
import functools
import inspect
import math
from collections.abc import Callable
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
from ..serializer import dumps, serialize

_RouterTargetT = TypeVar("_RouterTargetT", bound=FastAPI | APIRouter)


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
        return dumps(
            content,
            policy=self.policy,
            inf_mode=self.inf_mode,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")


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


def _convert_endpoint_result(
    result: Any,
    *,
    has_structured_response_model: bool,
    policy: SerializationPolicy,
) -> Any:
    """Convert non-Response endpoint return values according to FrameSafe policy."""
    if isinstance(result, Response):
        return result
    if has_structured_response_model and not _needs_framesafe_conversion(
        result, policy
    ):
        return result
    converted = serialize(result, policy=policy)
    if policy.max_output_bytes is not None:
        dumps(converted, policy=policy, ensure_ascii=False, separators=(",", ":"))
    return converted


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
        return orig_get_handler()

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
            return super().get_route_handler()

    _FrameSafeAPIRoute.__name__ = base_cls.__name__
    _FrameSafeAPIRoute.__qualname__ = base_cls.__qualname__
    return _FrameSafeAPIRoute


def _install_on_router(
    router: APIRouter,
    policy: SerializationPolicy,
    *,
    _visited: set[int] | None = None,
) -> None:
    """Configure FrameSafe conversion on ``router`` and its included sub-routers."""
    visited = _visited if _visited is not None else set()
    router_id = id(router)
    if router_id in visited:
        return
    visited.add(router_id)

    router.route_class = _make_framesafe_route_class(router.route_class, policy)

    route_lists: list[Any] = [router.routes]
    low_priority = getattr(router, "_low_priority_routes", None)
    if low_priority:
        route_lists.append(low_priority)

    for route_list in route_lists:
        for route in route_list:
            if isinstance(route, APIRoute):
                _attach_route_handler(route, policy)
                route.app = request_response(route.get_route_handler())
            else:
                original_router = getattr(route, "original_router", None)
                if isinstance(original_router, APIRouter):
                    _install_on_router(original_router, policy, _visited=visited)
                    if hasattr(route, "_effective_candidates_version"):
                        route._effective_candidates_version = None
                    if hasattr(route, "_effective_low_priority_routes_version"):
                        route._effective_low_priority_routes_version = None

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
        _install_on_router(sub_router, policy)
        return orig_include(sub_router, *args, **kwargs)

    _include_router_with_framesafe.__framesafe_orig__ = orig_include  # type: ignore[attr-defined]
    router.include_router = _include_router_with_framesafe  # type: ignore[method-assign]


def install(
    app: _RouterTargetT,
    policy: SerializationPolicy | None = None,
) -> _RouterTargetT:
    """Install automatic FrameSafe response serialization on a FastAPI app or router.

    After calling ``install(app, policy=...)``, endpoints attached to ``app`` (or
    included via ``app.include_router(...)``) can directly return Pandas
    DataFrames, Series, Indexes, NumPy arrays/scalars, or nested Python
    structures containing them without wrapping in ``FrameSafeResponse``.

    Notes:
        * Only routes on this ``app`` / ``router`` instance are configured;
          FastAPI and Starlette classes/functions are never monkey-patched
          globally.
        * ``response_model`` validation, response filtering (``include``,
          ``exclude``, ``exclude_none``, ``exclude_unset``, ``by_alias``), and
          ORM ``from_attributes`` continue to work normally.
        * Endpoints returning a Starlette/FastAPI ``Response`` instance directly
          bypass automatic conversion.
    """
    resolved_policy = policy if policy is not None else SerializationPolicy()
    target_router = app.router if isinstance(app, FastAPI) else app
    if not isinstance(target_router, APIRouter):
        raise TypeError(
            "install() expects a FastAPI application or APIRouter instance, "
            f"got {type(app).__name__}."
        )
    _install_on_router(target_router, resolved_policy)
    return app
