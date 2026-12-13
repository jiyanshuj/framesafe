"""FrameSafe: Safe Pandas DataFrame serialization for Python APIs."""

from __future__ import annotations

from typing import Any

from .config import (
    DEFAULT_POLICY,
    DatetimeMode,
    InfinityMode,
    MissingMode,
    SerializationPolicy,
)
from .exceptions import (
    FrameSafeError,
    KeyCollisionError,
    MaxDepthExceededError,
    MissingValueError,
    NonFiniteValueError,
    UnsupportedTypeError,
)
from .serializer import dumps, serialize, to_json_compatible

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_POLICY",
    "DatetimeMode",
    "FrameSafeError",
    "FrameSafeResponse",
    "InfinityMode",
    "KeyCollisionError",
    "MaxDepthExceededError",
    "MissingMode",
    "MissingValueError",
    "NonFiniteValueError",
    "SerializationPolicy",
    "UnsupportedTypeError",
    "__version__",
    "dumps",
    "serialize",
    "to_json_compatible",
]


def __getattr__(name: str) -> Any:
    if name == "FrameSafeResponse":
        from .integrations.fastapi import FrameSafeResponse

        return FrameSafeResponse
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
