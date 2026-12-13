"""Configuration and serialization policies for FrameSafe."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

InfinityMode = Literal["null", "error", "string"]
MissingMode = Literal["null", "error"]
DatetimeMode = Literal["iso", "epoch_ms"]

_VALID_INF_MODES = frozenset({"null", "error", "string"})
_VALID_NAN_MODES = frozenset({"null", "error"})
_VALID_DATETIME_MODES = frozenset({"iso", "epoch_ms"})


@dataclass(frozen=True, slots=True)
class SerializationPolicy:
    """Configurable policy controlling edge-case JSON serialization behavior.

    Attributes:
        inf_mode: How to handle ``+inf`` and ``-inf`` (``"null"``, ``"error"``,
            or ``"string"``).
        nan_mode: How to handle ``NaN``, ``NaT``, and ``pd.NA`` (``"null"`` or
            ``"error"``).
        datetime_mode: How to serialize datetimes and timestamps (``"iso"`` for
            ISO 8601 strings or ``"epoch_ms"`` for integer Unix milliseconds).
        max_depth: Maximum container nesting depth allowed before raising
            ``MaxDepthExceededError`` (default ``128``).
    """

    inf_mode: InfinityMode = "null"
    nan_mode: MissingMode = "null"
    datetime_mode: DatetimeMode = "iso"
    max_depth: int = 128

    def __post_init__(self) -> None:
        if self.inf_mode not in _VALID_INF_MODES:
            raise ValueError(
                f"Invalid inf_mode {self.inf_mode!r}. "
                "Expected 'null', 'error', or 'string'."
            )
        if self.nan_mode not in _VALID_NAN_MODES:
            raise ValueError(
                f"Invalid nan_mode {self.nan_mode!r}. Expected 'null' or 'error'."
            )
        if self.datetime_mode not in _VALID_DATETIME_MODES:
            raise ValueError(
                f"Invalid datetime_mode {self.datetime_mode!r}. "
                "Expected 'iso' or 'epoch_ms'."
            )
        if (
            isinstance(self.max_depth, bool)
            or not isinstance(self.max_depth, int)
            or self.max_depth < 1
        ):
            raise ValueError(
                f"Invalid max_depth {self.max_depth!r}. Expected an integer >= 1."
            )


DEFAULT_POLICY = SerializationPolicy()
