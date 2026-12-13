"""Public serialization entrypoints for FrameSafe."""

from __future__ import annotations

import json
from typing import Any

from .config import (
    DEFAULT_POLICY,
    DatetimeMode,
    InfinityMode,
    MissingMode,
    SerializationPolicy,
)
from .converters import convert_value


def _resolve_policy(
    policy: SerializationPolicy | None,
    inf_mode: InfinityMode | None,
    nan_mode: MissingMode | None,
    datetime_mode: DatetimeMode | None,
    max_depth: int | None,
) -> SerializationPolicy:
    base = policy if policy is not None else DEFAULT_POLICY
    if (
        inf_mode is None
        and nan_mode is None
        and datetime_mode is None
        and max_depth is None
    ):
        return base
    return SerializationPolicy(
        inf_mode=inf_mode if inf_mode is not None else base.inf_mode,
        nan_mode=nan_mode if nan_mode is not None else base.nan_mode,
        datetime_mode=(
            datetime_mode if datetime_mode is not None else base.datetime_mode
        ),
        max_depth=max_depth if max_depth is not None else base.max_depth,
    )


def serialize(
    data: Any,
    *,
    policy: SerializationPolicy | None = None,
    inf_mode: InfinityMode | None = None,
    nan_mode: MissingMode | None = None,
    datetime_mode: DatetimeMode | None = None,
    max_depth: int | None = None,
) -> Any:
    """Convert Pandas, NumPy, and nested Python objects into JSON-compatible types.

    Args:
        data: Input DataFrame, Series, NumPy object, or nested Python container.
        policy: Optional ``SerializationPolicy`` instance.
        inf_mode: Override for ``+inf`` / ``-inf`` handling (``"null"``, ``"error"``,
            or ``"string"``).
        nan_mode: Override for ``NaN`` / ``NaT`` / ``pd.NA`` handling (``"null"`` or
            ``"error"``).
        datetime_mode: Override for datetime formatting (``"iso"`` or ``"epoch_ms"``).
        max_depth: Override for maximum container nesting depth.

    Returns:
        A new structure composed strictly of JSON-compatible Python built-ins.
    """
    resolved = _resolve_policy(policy, inf_mode, nan_mode, datetime_mode, max_depth)
    return convert_value(data, resolved, "$", set())


def to_json_compatible(
    data: Any,
    *,
    policy: SerializationPolicy | None = None,
    inf_mode: InfinityMode | None = None,
    nan_mode: MissingMode | None = None,
    datetime_mode: DatetimeMode | None = None,
    max_depth: int | None = None,
) -> Any:
    """Alias for :func:`serialize`."""
    return serialize(
        data,
        policy=policy,
        inf_mode=inf_mode,
        nan_mode=nan_mode,
        datetime_mode=datetime_mode,
        max_depth=max_depth,
    )


def dumps(
    data: Any,
    *,
    policy: SerializationPolicy | None = None,
    inf_mode: InfinityMode | None = None,
    nan_mode: MissingMode | None = None,
    datetime_mode: DatetimeMode | None = None,
    max_depth: int | None = None,
    **json_kwargs: Any,
) -> str:
    """Serialize ``data`` into a strict JSON string with ``allow_nan=False``.

    Args:
        data: Input DataFrame, Series, NumPy object, or nested Python container.
        policy: Optional ``SerializationPolicy`` instance.
        inf_mode: Override for ``+inf`` / ``-inf`` handling (``"null"``, ``"error"``,
            or ``"string"``).
        nan_mode: Override for ``NaN`` / ``NaT`` / ``pd.NA`` handling (``"null"`` or
            ``"error"``).
        datetime_mode: Override for datetime formatting (``"iso"`` or ``"epoch_ms"``).
        max_depth: Override for maximum container nesting depth.
        **json_kwargs: Additional keyword arguments forwarded to ``json.dumps``
            (such as ``indent``, ``sort_keys``, ``ensure_ascii``, or ``separators``).
            Passing ``allow_nan=True`` raises ``ValueError``.

    Returns:
        A strict RFC 8259 compliant JSON string.
    """
    if "allow_nan" in json_kwargs:
        if json_kwargs["allow_nan"]:
            raise ValueError(
                "FrameSafe requires strict JSON serialization; "
                "allow_nan=True is not permitted."
            )
        json_kwargs = {k: v for k, v in json_kwargs.items() if k != "allow_nan"}

    converted = serialize(
        data,
        policy=policy,
        inf_mode=inf_mode,
        nan_mode=nan_mode,
        datetime_mode=datetime_mode,
        max_depth=max_depth,
    )
    return json.dumps(converted, allow_nan=False, **json_kwargs)
