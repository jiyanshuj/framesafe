"""Pytest and test-suite helpers for FrameSafe."""

from __future__ import annotations

from typing import Any

from .config import SerializationPolicy
from .diagnostics.report import DiagnosticReport
from .exceptions import MaxOutputSizeExceededError
from .serializer import dumps, inspect


def assert_json_safe(
    obj: Any,
    policy: SerializationPolicy | None = None,
    *,
    strict_warnings: bool = False,
    max_issues: int = 100,
    include_values: bool = False,
) -> DiagnosticReport:
    """Assert that ``obj`` is strictly JSON-serializable under ``policy``.

    Uses :func:`framesafe.inspect` so failures report every aggregated issue,
    location, and actionable suggestion cleanly in pytest tracebacks.

    Args:
        obj: DataFrame, NumPy object, or nested payload to check.
        policy: Optional :class:`SerializationPolicy` to enforce.
        strict_warnings: If ``True``, warning-severity issues (including
            truncated warnings past ``max_issues``) also fail.
        max_issues: Maximum diagnostic issue buckets to retain on the report.
        include_values: Opt in to including truncated ``repr()`` value previews
            in failures (not redacted).

    Returns:
        The :class:`DiagnosticReport` when the payload passes checks.

    Raises:
        AssertionError: If any error-severity issues (or warnings when
            ``strict_warnings=True``) are found, or if ``max_output_bytes`` is
            exceeded.
    """
    resolved = policy if policy is not None else SerializationPolicy()
    report = inspect(
        obj,
        policy=resolved,
        max_issues=max_issues,
        include_values=include_values,
    )

    failing_warnings = strict_warnings and report.has_warnings
    if not report.is_serializable or failing_warnings:
        header = "Payload is not JSON-safe according to FrameSafe Doctor:"
        if report.is_serializable and failing_warnings:
            header = (
                "Payload triggered strict warning checks according to FrameSafe Doctor:"
            )
        raise AssertionError(f"{header}\n{report.format()}")

    if resolved.max_output_bytes is not None:
        try:
            dumps(obj, policy=resolved, ensure_ascii=False, separators=(",", ":"))
        except MaxOutputSizeExceededError as exc:
            raise AssertionError(
                f"Payload is not JSON-safe according to FrameSafe Doctor:\n{exc}"
            ) from exc

    return report


__all__ = ["assert_json_safe"]
