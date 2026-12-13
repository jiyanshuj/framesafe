"""FrameSafe: Safe Pandas DataFrame serialization for Python APIs."""

from __future__ import annotations

from typing import Any

from .config import (
    DEFAULT_POLICY,
    JS_MAX_SAFE_INTEGER,
    DatetimeMode,
    Float32Mode,
    InfinityMode,
    JsIntegerMode,
    MissingMode,
    SerializationPolicy,
)
from .diagnostics import (
    DiagnosticIssue,
    DiagnosticReport,
    SerializationResult,
    Severity,
    TransformationSummary,
)
from .exceptions import (
    ExtendedPrecisionFloatError,
    FrameSafeError,
    KeyCollisionError,
    MaxDepthExceededError,
    MaxObjectsExceededError,
    MaxOutputSizeExceededError,
    MissingValueError,
    NonFiniteValueError,
    UnsafeIntegerError,
    UnsupportedTypeError,
)
from .serializer import (
    dumps,
    inspect,
    serialize,
    serialize_with_report,
    to_json_compatible,
)

__version__ = "0.2.0"

__all__ = [
    "DEFAULT_POLICY",
    "JS_MAX_SAFE_INTEGER",
    "DatetimeMode",
    "DiagnosticIssue",
    "DiagnosticReport",
    "ExtendedPrecisionFloatError",
    "Float32Mode",
    "FrameSafeError",
    "FrameSafeResponse",
    "InfinityMode",
    "JsIntegerMode",
    "KeyCollisionError",
    "MaxDepthExceededError",
    "MaxObjectsExceededError",
    "MaxOutputSizeExceededError",
    "MissingMode",
    "MissingValueError",
    "NonFiniteValueError",
    "SerializationPolicy",
    "SerializationResult",
    "Severity",
    "TransformationSummary",
    "UnsafeIntegerError",
    "UnsupportedTypeError",
    "__version__",
    "dumps",
    "inspect",
    "serialize",
    "serialize_with_report",
    "to_json_compatible",
]


def __getattr__(name: str) -> Any:
    if name == "FrameSafeResponse":
        from .integrations.fastapi import FrameSafeResponse

        return FrameSafeResponse
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
