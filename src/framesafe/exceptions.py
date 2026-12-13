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
