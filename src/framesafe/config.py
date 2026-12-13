"""Configuration and serialization policies for FrameSafe."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

InfinityMode = Literal["null", "error", "string"]
MissingMode = Literal["null", "error"]
DatetimeMode = Literal["iso", "epoch_ms"]
JsIntegerMode = Literal["allow", "error", "stringify"]
Float32Mode = Literal["shortest", "widen"]

JS_MAX_SAFE_INTEGER = 9_007_199_254_740_991

_VALID_INF_MODES = frozenset({"null", "error", "string"})
_VALID_NAN_MODES = frozenset({"null", "error"})
_VALID_DATETIME_MODES = frozenset({"iso", "epoch_ms"})
_VALID_JS_INT_MODES = frozenset({"allow", "error", "stringify"})
_VALID_FLOAT32_MODES = frozenset({"shortest", "widen"})


def _validate_positive_int(value: int | None, name: str) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"Invalid {name} {value!r}. Expected an integer >= 1.")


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
        js_safe_integers: How to handle integers outside ``[-2**53+1, 2**53-1]``
            (``"allow"``, ``"error"``, or ``"stringify"``).
        float32_mode: How to convert ``float32`` / ``float16`` values
            (``"shortest"`` for shortest round-trip decimal or ``"widen"`` for
            direct ``float64`` widening).
        max_depth: Maximum container nesting depth allowed before raising
            ``MaxDepthExceededError`` (default ``128``).
        max_objects: Optional opt-in maximum number of visited values/cells
            before raising ``MaxObjectsExceededError`` (default ``None``,
            unbounded; set e.g. ``1_000_000`` for untrusted inputs).
        max_output_bytes: Optional maximum UTF-8 JSON byte length enforced in
            ``dumps()`` before raising ``MaxOutputSizeExceededError``.
    """

    inf_mode: InfinityMode = "null"
    nan_mode: MissingMode = "null"
    datetime_mode: DatetimeMode = "iso"
    js_safe_integers: JsIntegerMode = "allow"
    float32_mode: Float32Mode = "shortest"
    max_depth: int = 128
    max_objects: int | None = None
    max_output_bytes: int | None = None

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
        if self.js_safe_integers not in _VALID_JS_INT_MODES:
            raise ValueError(
                f"Invalid js_safe_integers {self.js_safe_integers!r}. "
                "Expected 'allow', 'error', or 'stringify'."
            )
        if self.float32_mode not in _VALID_FLOAT32_MODES:
            raise ValueError(
                f"Invalid float32_mode {self.float32_mode!r}. "
                "Expected 'shortest' or 'widen'."
            )
        _validate_positive_int(self.max_depth, "max_depth")
        _validate_positive_int(self.max_objects, "max_objects")
        _validate_positive_int(self.max_output_bytes, "max_output_bytes")


DEFAULT_POLICY = SerializationPolicy()
