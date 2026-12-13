"""Optional FastAPI integration for FrameSafe."""

from __future__ import annotations

from typing import Any

try:
    from fastapi.responses import JSONResponse
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "FastAPI is required to use framesafe.integrations.fastapi. "
        "Install it with: pip install framesafe[fastapi]"
    ) from exc

from ..config import InfinityMode, SerializationPolicy
from ..serializer import dumps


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
          or ``response_class=FrameSafeResponse`` on a route does **not** bypass
          ``jsonable_encoder`` when the endpoint returns raw objects—FastAPI still
          runs ``jsonable_encoder`` before ``FrameSafeResponse.render()`` is called.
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
