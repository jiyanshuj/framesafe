"""FrameSafe: Safe Pandas DataFrame serialization for Python APIs."""

from __future__ import annotations

from typing import Any

from .config import (
    DEFAULT_POLICY,
    JS_MAX_SAFE_INTEGER,
    BytesMode,
    DatetimeMode,
    DecimalMode,
    Float32Mode,
    InfinityMode,
    JsIntegerMode,
    MissingMode,
    SerializationPolicy,
    clear_registered_types,
    register_type,
    unregister_type,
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
    "BytesMode",
    "DatetimeMode",
    "DecimalMode",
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
    "clear_registered_types",
    "dumps",
    "inspect",
    "register_type",
    "serialize",
    "serialize_with_report",
    "to_json_compatible",
    "unregister_type",
]


def __getattr__(name: str) -> Any:
    if name == "FrameSafeResponse":
        from .integrations.fastapi import FrameSafeResponse

        return FrameSafeResponse
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
