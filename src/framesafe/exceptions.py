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
            f"Key collision for key {json_key!r} at {path}. "
            "Duplicate DataFrame column names or keys that collide under Python "
            "or JSON equality are rejected to prevent silent data loss."
        )


class MaxDepthExceededError(FrameSafeError, ValueError):
    """Raised when container nesting exceeds the configured max_depth limit."""

    def __init__(self, max_depth: int, path: str = "$") -> None:
        self.max_depth = max_depth
        self.path = path
        super().__init__(f"Maximum nesting depth ({max_depth}) exceeded at {path}.")


class MaxObjectsExceededError(FrameSafeError, ValueError):
    """Raised when the total visited object count exceeds max_objects."""

    def __init__(self, max_objects: int, path: str = "$") -> None:
        self.max_objects = max_objects
        self.path = path
        super().__init__(
            f"Maximum object count ({max_objects}) exceeded at {path}. "
            "Pass max_objects=None or increase SerializationPolicy(max_objects=...) "
            "to allow larger payloads."
        )


class MaxOutputSizeExceededError(FrameSafeError, ValueError):
    """Raised when serialized JSON output exceeds max_output_bytes."""

    def __init__(self, actual_bytes: int, max_output_bytes: int) -> None:
        self.actual_bytes = actual_bytes
        self.max_output_bytes = max_output_bytes
        super().__init__(
            f"Serialized JSON output size ({actual_bytes} bytes) exceeds "
            f"max_output_bytes ({max_output_bytes} bytes)."
        )


class UnsafeIntegerError(FrameSafeError, ValueError):
    """Raised when an integer exceeds JavaScript's safe integer range."""

    def __init__(self, path: str = "$") -> None:
        self.path = path
        super().__init__(
            f"Integer outside JavaScript safe range [-(2**53-1), 2**53-1] "
            f"encountered at {path} with js_safe_integers='error'."
        )


class ExtendedPrecisionFloatError(FrameSafeError, ValueError):
    """Raised when an extended-precision NumPy float loses precision or overflows."""

    def __init__(self, path: str = "$") -> None:
        self.path = path
        super().__init__(
            f"Extended-precision NumPy float at {path} cannot be represented in "
            "IEEE-754 float64 without precision loss or overflow."
        )


class NonDefaultIndexError(FrameSafeError, ValueError):
    """Raised when a non-default DataFrame index is encountered with index='error'."""

    def __init__(self, path: str = "$") -> None:
        self.path = path
        super().__init__(
            f"Non-default index encountered at {path} with index='error'. "
            "Pass index='include' to preserve index labels or index='drop' to omit."
        )
