"""Configuration, serialization policies, and custom type handler registry."""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, Literal, overload

InfinityMode = Literal["null", "error", "string"]
MissingMode = Literal["null", "error"]
DatetimeMode = Literal["iso", "epoch_ms"]
JsIntegerMode = Literal["allow", "error", "stringify"]
Float32Mode = Literal["shortest", "widen"]
DecimalMode = Literal["str", "float"]
BytesMode = Literal["base64", "error"]
IndexMode = Literal["drop", "include", "error"]
MultiIndexMode = Literal["join", "nest"]

JS_MAX_SAFE_INTEGER = 9_007_199_254_740_991

_VALID_INF_MODES = frozenset({"null", "error", "string"})
_VALID_NAN_MODES = frozenset({"null", "error"})
_VALID_DATETIME_MODES = frozenset({"iso", "epoch_ms"})
_VALID_JS_INT_MODES = frozenset({"allow", "error", "stringify"})
_VALID_FLOAT32_MODES = frozenset({"shortest", "widen"})
_VALID_DECIMAL_MODES = frozenset({"str", "float"})
_VALID_BYTES_MODES = frozenset({"base64", "error"})
_VALID_INDEX_MODES = frozenset({"drop", "include", "error"})
_VALID_MULTIINDEX_MODES = frozenset({"join", "nest"})

_GLOBAL_TYPE_LOCK = threading.RLock()
_GLOBAL_TYPE_HANDLERS: dict[type[Any], Callable[[Any], Any]] = {}


def _validate_positive_int(
    value: int | None,
    name: str,
    *,
    allow_none: bool = True,
) -> None:
    if value is None:
        if allow_none:
            return
        raise ValueError(f"Invalid {name} {value!r}. Expected an integer >= 1.")
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"Invalid {name} {value!r}. Expected an integer >= 1.")


def _validate_type_handlers(
    handlers: Mapping[type[Any], Callable[[Any], Any]] | None,
) -> MappingProxyType[type[Any], Callable[[Any], Any]] | None:
    if handlers is None:
        return None
    validated: dict[type[Any], Callable[[Any], Any]] = {}
    for cls, fn in handlers.items():
        if not isinstance(cls, type):
            raise TypeError(
                f"type_handlers keys must be types, got {type(cls).__name__!r}."
            )
        if not callable(fn):
            raise TypeError(f"type_handlers[{cls.__name__}] must be callable.")
        validated[cls] = fn
    return MappingProxyType(validated)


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
        decimal_mode: How to convert ``decimal.Decimal`` (``"str"`` or ``"float"``).
        bytes_mode: How to convert ``bytes`` / ``bytearray`` / ``np.bytes_``
            (``"base64"`` or ``"error"``).
        index: How to handle meaningful (non-default) DataFrame row indexes:
            ``"include"`` (default, preserves labels in row dicts while omitting
            unnamed default 0-based ``RangeIndex``), ``"drop"`` (omits index and
            emits Doctor ``WARNING``), or ``"error"`` (raises ``NonDefaultIndexError``).
        multiindex_mode: How to represent Pandas ``MultiIndex`` columns:
            ``"join"`` (default, flattens levels with ``multiindex_sep``) or
            ``"nest"`` (nests columns into nested dictionaries).
        multiindex_sep: Separator string used when ``multiindex_mode="join"``
            (default ``"_"``).
        type_handlers: Optional mapping of custom types to conversion callables
            whose outputs remain subject to all FrameSafe safety policies.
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
    decimal_mode: DecimalMode = "str"
    bytes_mode: BytesMode = "base64"
    index: IndexMode = "include"
    multiindex_mode: MultiIndexMode = "join"
    multiindex_sep: str = "_"
    type_handlers: Mapping[type[Any], Callable[[Any], Any]] | None = None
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
        if self.decimal_mode not in _VALID_DECIMAL_MODES:
            raise ValueError(
                f"Invalid decimal_mode {self.decimal_mode!r}. "
                "Expected 'str' or 'float'."
            )
        if self.bytes_mode not in _VALID_BYTES_MODES:
            raise ValueError(
                f"Invalid bytes_mode {self.bytes_mode!r}. Expected 'base64' or 'error'."
            )
        if self.index not in _VALID_INDEX_MODES:
            raise ValueError(
                f"Invalid index policy {self.index!r}. "
                "Expected 'drop', 'include', or 'error'."
            )
        if self.multiindex_mode not in _VALID_MULTIINDEX_MODES:
            raise ValueError(
                f"Invalid multiindex_mode {self.multiindex_mode!r}. "
                "Expected 'join' or 'nest'."
            )
        if not isinstance(self.multiindex_sep, str):
            raise ValueError(
                f"Invalid multiindex_sep {self.multiindex_sep!r}. Expected str."
            )
        object.__setattr__(
            self, "type_handlers", _validate_type_handlers(self.type_handlers)
        )
        _validate_positive_int(self.max_depth, "max_depth", allow_none=False)
        _validate_positive_int(self.max_objects, "max_objects")
        _validate_positive_int(self.max_output_bytes, "max_output_bytes")


@overload
def register_type(
    cls: type[Any], fn: Callable[[Any], Any], *, policy: None = None
) -> Callable[[Any], Any]: ...


@overload
def register_type(
    cls: type[Any], fn: Callable[[Any], Any], *, policy: SerializationPolicy
) -> SerializationPolicy: ...


def register_type(
    cls: type[Any],
    fn: Callable[[Any], Any],
    *,
    policy: SerializationPolicy | None = None,
) -> Callable[[Any], Any] | SerializationPolicy:
    """Register a custom type converter globally or onto a ``SerializationPolicy``.

    When ``policy`` is omitted, registers ``cls -> fn`` in the global FrameSafe
    registry and returns ``fn`` (usable as a decorator or direct call). When
    ``policy`` is provided, returns a new ``SerializationPolicy`` with ``cls``
    added without mutating global state.
    """
    if not isinstance(cls, type):
        raise TypeError(f"cls must be a type, got {type(cls).__name__!r}.")
    if not callable(fn):
        raise TypeError("handler must be callable.")
    if policy is not None:
        merged = dict(policy.type_handlers) if policy.type_handlers else {}
        merged[cls] = fn
        return replace(policy, type_handlers=merged)
    with _GLOBAL_TYPE_LOCK:
        _GLOBAL_TYPE_HANDLERS[cls] = fn
    return fn


def unregister_type(cls: type[Any]) -> None:
    """Remove a custom type converter from the global registry if present."""
    with _GLOBAL_TYPE_LOCK:
        _GLOBAL_TYPE_HANDLERS.pop(cls, None)


def clear_registered_types() -> None:
    """Clear all globally registered custom type converters."""
    with _GLOBAL_TYPE_LOCK:
        _GLOBAL_TYPE_HANDLERS.clear()


def get_registered_types() -> Mapping[type[Any], Callable[[Any], Any]]:
    """Return an immutable snapshot of globally registered custom type converters."""
    with _GLOBAL_TYPE_LOCK:
        return MappingProxyType(dict(_GLOBAL_TYPE_HANDLERS))


DEFAULT_POLICY = SerializationPolicy()
