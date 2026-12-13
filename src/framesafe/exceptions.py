"""Custom exception types raised by FrameSafe."""

from __future__ import annotations


class FrameSafeError(Exception):
    """Base exception for all FrameSafe serialization errors."""


class UnsupportedTypeError(FrameSafeError, TypeError):
    """Raised when an object cannot be converted to a JSON-compatible value."""

    def __init__(self, value: object, path: str = "$") -> None:
        self.value_type = type(value).__name__
        self.path = path
        super().__init__(
            f"Unsupported type '{self.value_type}' at {path}. "
            "Convert the value to a standard Python, NumPy, or Pandas type "
            "before serializing."
        )


class NonFiniteValueError(FrameSafeError, ValueError):
    """Raised in strict infinity mode when +inf or -inf is encountered."""

    def __init__(self, value: float, path: str = "$") -> None:
        self.value = value
        self.path = path
        label = "-inf" if value < 0 else "inf"
        super().__init__(
            f"Non-finite float '{label}' encountered at {path} with inf_mode='error'."
        )


class MissingValueError(FrameSafeError, ValueError):
    """Raised in strict missing-value mode when NaN, NaT, or pd.NA is encountered."""

    def __init__(self, value: object, path: str = "$") -> None:
        self.value = value
        self.path = path
        super().__init__(
            f"Missing value {value!r} encountered at {path} with nan_mode='error'."
        )


class KeyCollisionError(FrameSafeError, ValueError):
    """Raised when duplicate columns or dictionary keys collide during serialization."""

    def __init__(self, json_key: str, path: str = "$") -> None:
        self.json_key = json_key
        self.path = path
        super().__init__(
            f"Key collision for JSON key {json_key!r} at {path}. "
            "Duplicate DataFrame column names or keys that serialize to the same "
            "JSON key are rejected to prevent silent data loss."
        )


class MaxDepthExceededError(FrameSafeError, ValueError):
    """Raised when container nesting exceeds the configured max_depth limit."""

    def __init__(self, max_depth: int, path: str = "$") -> None:
        self.max_depth = max_depth
        self.path = path
        super().__init__(f"Maximum nesting depth ({max_depth}) exceeded at {path}.")
