"""Public serialization and diagnostic entrypoints for FrameSafe."""

from __future__ import annotations

import json
from typing import Any

from .config import (
    DEFAULT_POLICY,
    BytesMode,
    DatetimeMode,
    DecimalMode,
    Float32Mode,
    IndexMode,
    InfinityMode,
    JsIntegerMode,
    MissingMode,
    MultiIndexMode,
    SerializationPolicy,
)
from .converters import convert_value, run_traversal
from .diagnostics.report import DiagnosticReport, SerializationResult
from .exceptions import MaxOutputSizeExceededError

_DISALLOWED_JSON_KWARGS = frozenset({"cls", "default", "skipkeys", "check_circular"})
_ALLOWED_JSON_KWARGS = frozenset(
    {"indent", "sort_keys", "ensure_ascii", "separators", "allow_nan"}
)
_RFC8259_WHITESPACE = " \t\r\n"


def _resolve_policy(
    policy: SerializationPolicy | None,
    inf_mode: InfinityMode | None,
    nan_mode: MissingMode | None,
    datetime_mode: DatetimeMode | None,
    js_safe_integers: JsIntegerMode | None,
    float32_mode: Float32Mode | None,
    decimal_mode: DecimalMode | None,
    bytes_mode: BytesMode | None,
    index: IndexMode | None,
    multiindex_mode: MultiIndexMode | None,
    multiindex_sep: str | None,
    max_depth: int | None,
    max_objects: int | None,
    max_output_bytes: int | None,
) -> SerializationPolicy:
    base = policy if policy is not None else DEFAULT_POLICY
    if (
        inf_mode is None
        and nan_mode is None
        and datetime_mode is None
        and js_safe_integers is None
        and float32_mode is None
        and decimal_mode is None
        and bytes_mode is None
        and index is None
        and multiindex_mode is None
        and multiindex_sep is None
        and max_depth is None
        and max_objects is None
        and max_output_bytes is None
    ):
        return base
    return SerializationPolicy(
        inf_mode=inf_mode if inf_mode is not None else base.inf_mode,
        nan_mode=nan_mode if nan_mode is not None else base.nan_mode,
        datetime_mode=(
            datetime_mode if datetime_mode is not None else base.datetime_mode
        ),
        js_safe_integers=(
            js_safe_integers if js_safe_integers is not None else base.js_safe_integers
        ),
        float32_mode=(float32_mode if float32_mode is not None else base.float32_mode),
        decimal_mode=(decimal_mode if decimal_mode is not None else base.decimal_mode),
        bytes_mode=bytes_mode if bytes_mode is not None else base.bytes_mode,
        index=index if index is not None else base.index,
        multiindex_mode=(
            multiindex_mode if multiindex_mode is not None else base.multiindex_mode
        ),
        multiindex_sep=(
            multiindex_sep if multiindex_sep is not None else base.multiindex_sep
        ),
        type_handlers=base.type_handlers,
        max_depth=max_depth if max_depth is not None else base.max_depth,
        max_objects=max_objects if max_objects is not None else base.max_objects,
        max_output_bytes=(
            max_output_bytes if max_output_bytes is not None else base.max_output_bytes
        ),
    )


def _validate_json_kwargs(json_kwargs: dict[str, Any]) -> dict[str, Any]:
    for key in json_kwargs:
        if key in _DISALLOWED_JSON_KWARGS:
            raise ValueError(
                f"Argument {key!r} is not permitted in dumps() because it can "
                "bypass FrameSafe strict JSON guarantees."
            )
        if key not in _ALLOWED_JSON_KWARGS:
            raise TypeError(f"dumps() got an unexpected keyword argument {key!r}.")

    cleaned = dict(json_kwargs)
    if "allow_nan" in cleaned:
        allow_nan = cleaned.pop("allow_nan")
        if not isinstance(allow_nan, bool):
            raise ValueError(
                f"Invalid allow_nan {allow_nan!r}; expected bool (False only)."
            )
        if allow_nan:
            raise ValueError(
                "FrameSafe requires strict JSON serialization; "
                "allow_nan=True is not permitted."
            )

    for bool_key in ("ensure_ascii", "sort_keys"):
        if bool_key in cleaned and not isinstance(cleaned[bool_key], bool):
            raise ValueError(
                f"Invalid {bool_key} {cleaned[bool_key]!r}; expected bool."
            )

    if "separators" in cleaned and cleaned["separators"] is not None:
        seps = cleaned["separators"]
        if (
            not isinstance(seps, (tuple, list))
            or len(seps) != 2
            or not isinstance(seps[0], str)
            or not isinstance(seps[1], str)
            or seps[0].strip(_RFC8259_WHITESPACE) != ","
            or seps[1].strip(_RFC8259_WHITESPACE) != ":"
        ):
            raise ValueError(
                "Invalid separators; expected a 2-tuple of strings containing "
                "only ',' and ':' padded with RFC 8259 whitespace (' ', '\\t', "
                "'\\r', '\\n')."
            )

    if "indent" in cleaned and cleaned["indent"] is not None:
        indent = cleaned["indent"]
        if isinstance(indent, bool) or not isinstance(indent, (int, str)):
            raise ValueError(
                f"Invalid indent {indent!r}; expected None, int, or RFC 8259 "
                "whitespace str."
            )
        if isinstance(indent, str) and indent.strip(_RFC8259_WHITESPACE) != "":
            raise ValueError(
                "Invalid indent string; only RFC 8259 whitespace (' ', '\\t', "
                "'\\r', '\\n') is permitted."
            )

    return cleaned


def serialize(
    data: Any,
    *,
    policy: SerializationPolicy | None = None,
    inf_mode: InfinityMode | None = None,
    nan_mode: MissingMode | None = None,
    datetime_mode: DatetimeMode | None = None,
    js_safe_integers: JsIntegerMode | None = None,
    float32_mode: Float32Mode | None = None,
    decimal_mode: DecimalMode | None = None,
    bytes_mode: BytesMode | None = None,
    index: IndexMode | None = None,
    multiindex_mode: MultiIndexMode | None = None,
    multiindex_sep: str | None = None,
    max_depth: int | None = None,
    max_objects: int | None = None,
) -> Any:
    """Convert Pandas, NumPy, and nested Python objects into JSON-compatible types."""
    resolved = _resolve_policy(
        policy,
        inf_mode,
        nan_mode,
        datetime_mode,
        js_safe_integers,
        float32_mode,
        decimal_mode,
        bytes_mode,
        index,
        multiindex_mode,
        multiindex_sep,
        max_depth,
        max_objects,
        None,
    )
    return convert_value(data, resolved, "$", set())


def to_json_compatible(
    data: Any,
    *,
    policy: SerializationPolicy | None = None,
    inf_mode: InfinityMode | None = None,
    nan_mode: MissingMode | None = None,
    datetime_mode: DatetimeMode | None = None,
    js_safe_integers: JsIntegerMode | None = None,
    float32_mode: Float32Mode | None = None,
    decimal_mode: DecimalMode | None = None,
    bytes_mode: BytesMode | None = None,
    index: IndexMode | None = None,
    multiindex_mode: MultiIndexMode | None = None,
    multiindex_sep: str | None = None,
    max_depth: int | None = None,
    max_objects: int | None = None,
) -> Any:
    """Alias for :func:`serialize`."""
    return serialize(
        data,
        policy=policy,
        inf_mode=inf_mode,
        nan_mode=nan_mode,
        datetime_mode=datetime_mode,
        js_safe_integers=js_safe_integers,
        float32_mode=float32_mode,
        decimal_mode=decimal_mode,
        bytes_mode=bytes_mode,
        index=index,
        multiindex_mode=multiindex_mode,
        multiindex_sep=multiindex_sep,
        max_depth=max_depth,
        max_objects=max_objects,
    )


def inspect(
    data: Any,
    *,
    policy: SerializationPolicy | None = None,
    inf_mode: InfinityMode | None = None,
    nan_mode: MissingMode | None = None,
    datetime_mode: DatetimeMode | None = None,
    js_safe_integers: JsIntegerMode | None = None,
    float32_mode: Float32Mode | None = None,
    decimal_mode: DecimalMode | None = None,
    bytes_mode: BytesMode | None = None,
    index: IndexMode | None = None,
    multiindex_mode: MultiIndexMode | None = None,
    multiindex_sep: str | None = None,
    max_depth: int | None = None,
    max_objects: int | None = None,
    max_issues: int = 100,
    include_values: bool = False,
) -> DiagnosticReport:
    """Inspect ``data`` for serialization errors, data loss, and precision risks.

    Uses the same traversal and policy engine as :func:`serialize` without
    raising on the first error, aggregating repeated issues across columns/arrays
    and excluding raw values unless ``include_values=True``.
    """
    resolved = _resolve_policy(
        policy,
        inf_mode,
        nan_mode,
        datetime_mode,
        js_safe_integers,
        float32_mode,
        decimal_mode,
        bytes_mode,
        index,
        multiindex_mode,
        multiindex_sep,
        max_depth,
        max_objects,
        None,
    )
    _, collector = run_traversal(
        data,
        resolved,
        collect_diagnostics=True,
        raise_on_error=False,
        build_output=False,
        max_issues=max_issues,
        include_values=include_values,
    )
    assert collector is not None
    return collector.build_report()


def serialize_with_report(
    data: Any,
    *,
    policy: SerializationPolicy | None = None,
    inf_mode: InfinityMode | None = None,
    nan_mode: MissingMode | None = None,
    datetime_mode: DatetimeMode | None = None,
    js_safe_integers: JsIntegerMode | None = None,
    float32_mode: Float32Mode | None = None,
    decimal_mode: DecimalMode | None = None,
    bytes_mode: BytesMode | None = None,
    index: IndexMode | None = None,
    multiindex_mode: MultiIndexMode | None = None,
    multiindex_sep: str | None = None,
    max_depth: int | None = None,
    max_objects: int | None = None,
    max_issues: int = 100,
    include_values: bool = False,
) -> SerializationResult:
    """Serialize ``data`` and return converted data plus a :class:`DiagnosticReport`.

    Raises policy-configured errors identically to :func:`serialize`.
    """
    resolved = _resolve_policy(
        policy,
        inf_mode,
        nan_mode,
        datetime_mode,
        js_safe_integers,
        float32_mode,
        decimal_mode,
        bytes_mode,
        index,
        multiindex_mode,
        multiindex_sep,
        max_depth,
        max_objects,
        None,
    )
    output, collector = run_traversal(
        data,
        resolved,
        collect_diagnostics=True,
        raise_on_error=True,
        build_output=True,
        max_issues=max_issues,
        include_values=include_values,
    )
    assert collector is not None
    return SerializationResult(data=output, report=collector.build_report())


def dumps(
    data: Any,
    *,
    policy: SerializationPolicy | None = None,
    inf_mode: InfinityMode | None = None,
    nan_mode: MissingMode | None = None,
    datetime_mode: DatetimeMode | None = None,
    js_safe_integers: JsIntegerMode | None = None,
    float32_mode: Float32Mode | None = None,
    decimal_mode: DecimalMode | None = None,
    bytes_mode: BytesMode | None = None,
    index: IndexMode | None = None,
    multiindex_mode: MultiIndexMode | None = None,
    multiindex_sep: str | None = None,
    max_depth: int | None = None,
    max_objects: int | None = None,
    max_output_bytes: int | None = None,
    **json_kwargs: Any,
) -> str:
    """Serialize ``data`` into a strict JSON string with ``allow_nan=False``."""
    safe_kwargs = _validate_json_kwargs(json_kwargs)
    resolved = _resolve_policy(
        policy,
        inf_mode,
        nan_mode,
        datetime_mode,
        js_safe_integers,
        float32_mode,
        decimal_mode,
        bytes_mode,
        index,
        multiindex_mode,
        multiindex_sep,
        max_depth,
        max_objects,
        max_output_bytes,
    )
    converted = convert_value(data, resolved, "$", set())
    output = json.dumps(converted, allow_nan=False, **safe_kwargs)
    if resolved.max_output_bytes is not None:
        encoded_len = len(output.encode("utf-8"))
        if encoded_len > resolved.max_output_bytes:
            raise MaxOutputSizeExceededError(encoded_len, resolved.max_output_bytes)
    return output
