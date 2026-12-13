"""Structured diagnostic models, aggregation, and report formatting."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from typing import Any, Literal, TextIO

Severity = Literal["error", "warning", "info"]


@dataclass(frozen=True, slots=True)
class DiagnosticIssue:
    """Single aggregated diagnostic finding from inspection or serialization."""

    code: str
    severity: Severity
    title: str
    message: str
    path: str
    suggestion: str
    count: int = 1
    column: str | None = None
    row: int | None = None
    dtype: str | None = None
    sample_rows: tuple[int, ...] = ()
    sample_values: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Convert this issue into a JSON-compatible dictionary."""
        return {
            "code": self.code,
            "severity": self.severity,
            "title": self.title,
            "message": self.message,
            "path": self.path,
            "suggestion": self.suggestion,
            "count": self.count,
            "column": self.column,
            "row": self.row,
            "dtype": self.dtype,
            "sample_rows": list(self.sample_rows),
            "sample_values": list(self.sample_values),
        }


@dataclass(frozen=True, slots=True)
class TransformationSummary:
    """Counts of data transformations and potential information-loss events."""

    nan_to_null: int = 0
    nat_to_null: int = 0
    na_to_null: int = 0
    inf_to_null: int = 0
    inf_to_string: int = 0
    timestamps_converted: int = 0
    timedeltas_converted: int = 0
    periods_converted: int = 0
    integers_unsafe_for_js: int = 0
    integers_stringified_for_js: int = 0
    dropped_index_labels: int = 0
    objects_visited: int = 0

    def to_dict(self) -> dict[str, int]:
        """Return transformation counts as a plain dictionary."""
        return {
            "nan_to_null": self.nan_to_null,
            "nat_to_null": self.nat_to_null,
            "na_to_null": self.na_to_null,
            "inf_to_null": self.inf_to_null,
            "inf_to_string": self.inf_to_string,
            "timestamps_converted": self.timestamps_converted,
            "timedeltas_converted": self.timedeltas_converted,
            "periods_converted": self.periods_converted,
            "integers_unsafe_for_js": self.integers_unsafe_for_js,
            "integers_stringified_for_js": self.integers_stringified_for_js,
            "dropped_index_labels": self.dropped_index_labels,
            "objects_visited": self.objects_visited,
        }


@dataclass(frozen=True, slots=True)
class DiagnosticReport:
    """Complete diagnostic and transformation report for a payload."""

    issues: tuple[DiagnosticIssue, ...]
    transformations: TransformationSummary
    dtypes: dict[str, int] = field(default_factory=dict)
    converted_types: dict[str, int] = field(default_factory=dict)
    truncated: bool = False
    _has_errors: bool | None = field(default=None, repr=False)

    @property
    def errors(self) -> tuple[DiagnosticIssue, ...]:
        """Return all error-severity issues."""
        return tuple(i for i in self.issues if i.severity == "error")

    @property
    def warnings(self) -> tuple[DiagnosticIssue, ...]:
        """Return all warning-severity issues."""
        return tuple(i for i in self.issues if i.severity == "warning")

    @property
    def infos(self) -> tuple[DiagnosticIssue, ...]:
        """Return all info-severity issues."""
        return tuple(i for i in self.issues if i.severity == "info")

    @property
    def is_serializable(self) -> bool:
        """True when no error-severity issues were detected under the active policy."""
        if self._has_errors is not None:
            return not self._has_errors
        return not any(i.severity == "error" for i in self.issues)

    def to_dict(self) -> dict[str, Any]:
        """Convert the full report into a JSON-compatible dictionary."""
        return {
            "is_serializable": self.is_serializable,
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "info_count": len(self.infos),
            "truncated": self.truncated,
            "dtypes": dict(self.dtypes),
            "converted_types": dict(self.converted_types),
            "transformations": self.transformations.to_dict(),
            "issues": [issue.to_dict() for issue in self.issues],
        }

    def to_json(self, *, indent: int | None = 2) -> str:
        """Serialize this diagnostic report as a strict JSON string."""
        return json.dumps(self.to_dict(), allow_nan=False, indent=indent)

    def to_markdown(self) -> str:
        """Format this diagnostic report as GitHub-flavored Markdown."""

        def _md_cell(value: str) -> str:
            return value.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")

        status = "Serializable" if self.is_serializable else "Not serializable"
        lines = [
            "# FrameSafe Doctor Report",
            "",
            f"- **Status:** {status}",
            (
                f"- **Summary:** {len(self.errors)} errors, "
                f"{len(self.warnings)} warnings, {len(self.infos)} info"
            ),
        ]
        if self.truncated:
            lines.append("- **Truncated:** Additional issues omitted by `max_issues`.")

        lines.append("")
        if not self.issues:
            lines.append("No issues detected.")
        else:
            lines.extend(
                [
                    "## Issues",
                    "",
                    "| Code | Severity | Location | Affected | Details | Suggestion |",
                    "| --- | --- | --- | ---: | --- | --- |",
                ]
            )
            for issue in self.issues:
                location = (
                    f"column `{issue.column}`"
                    if issue.column is not None
                    else f"`{issue.path}`"
                )
                lines.append(
                    f"| `{_md_cell(issue.code)}` "
                    f"| `{_md_cell(issue.severity.upper())}` "
                    f"| {_md_cell(location)} "
                    f"| {issue.count} "
                    f"| **{_md_cell(issue.title)}:** {_md_cell(issue.message)} "
                    f"| {_md_cell(issue.suggestion)} |"
                )

        non_zero_transforms = [
            (key, val)
            for key, val in self.transformations.to_dict().items()
            if val > 0 and key != "objects_visited"
        ]
        if non_zero_transforms or self.converted_types:
            lines.extend(["", "## Transformations & Converted Types", ""])
            for key, val in non_zero_transforms:
                lines.append(f"- `{key}`: {val}")
            for type_name, count in sorted(self.converted_types.items()):
                lines.append(f"- `{type_name}`: {count}")

        return "\n".join(lines)

    def format(self) -> str:
        """Format a human-readable FrameSafe Doctor report."""
        lines = ["FrameSafe Doctor — Diagnostic Report", "=" * 38]
        if not self.issues:
            lines.append("No issues detected.")
        else:
            for issue in self.issues:
                location = (
                    f"Column: {issue.column}"
                    if issue.column is not None
                    else f"Path: {issue.path}"
                )
                count_suffix = f" ({issue.count} affected)" if issue.count > 1 else ""
                lines.append(
                    f"[{issue.severity.upper()}] {issue.code} — "
                    f"{issue.title}{count_suffix}"
                )
                lines.append(f"  {location}")
                lines.append(f"  {issue.message}")
                lines.append(f"  Suggestion: {issue.suggestion}")
        if self.truncated:
            lines.append("  (Additional issues truncated by max_issues limit.)")
        lines.append(
            f"Summary: {len(self.errors)} errors, {len(self.warnings)} warnings, "
            f"{len(self.infos)} info | serializable={self.is_serializable}"
        )
        return "\n".join(lines)

    def print(self, file: TextIO | None = None) -> None:
        """Print the formatted diagnostic report."""
        print(self.format(), file=file or sys.stdout)

    def __str__(self) -> str:
        return self.format()


@dataclass(frozen=True, slots=True)
class SerializationResult:
    """Result returned by :func:`framesafe.serialize_with_report`."""

    data: Any
    report: DiagnosticReport


@dataclass(slots=True)
class _IssueBucket:
    code: str
    severity: Severity
    title: str
    message: str
    path: str
    suggestion: str
    count: int = 0
    column: str | None = None
    row: int | None = None
    dtype: str | None = None
    sample_rows: list[int] = field(default_factory=list)
    sample_values: list[str] = field(default_factory=list)


class DiagnosticCollector:
    """Aggregates issues, transformation counts, and dtypes during traversal."""

    def __init__(self, *, max_issues: int = 100, include_values: bool = False) -> None:
        if (
            isinstance(max_issues, bool)
            or not isinstance(max_issues, int)
            or max_issues < 1
        ):
            raise ValueError(
                f"Invalid max_issues {max_issues!r}. Expected an integer >= 1."
            )
        self.max_issues = max_issues
        self.include_values = include_values
        self._buckets: dict[tuple[str, str | None, str], _IssueBucket] = {}
        self.truncated = False
        self.has_errors = False
        self.dtypes: dict[str, int] = {}
        self.converted_types: dict[str, int] = {}

        # Transformation / loss counters
        self.nan_to_null = 0
        self.nat_to_null = 0
        self.na_to_null = 0
        self.inf_to_null = 0
        self.inf_to_string = 0
        self.timestamps_converted = 0
        self.timedeltas_converted = 0
        self.periods_converted = 0
        self.integers_unsafe_for_js = 0
        self.integers_stringified_for_js = 0
        self.dropped_index_labels = 0
        self.objects_visited = 0

    def record_dtype(self, dtype: object) -> None:
        key = str(dtype)
        self.dtypes[key] = self.dtypes.get(key, 0) + 1

    def record_converted_type(self, type_name: str, count: int = 1) -> None:
        self.converted_types[type_name] = self.converted_types.get(type_name, 0) + count

    def add_issue(
        self,
        *,
        code: str,
        severity: Severity,
        title: str,
        message: str,
        path: str,
        suggestion: str,
        count: int = 1,
        column: str | None = None,
        row: int | None = None,
        dtype: str | None = None,
        raw_value: object = None,
        has_raw_value: bool = False,
        group_key: str | None = None,
    ) -> None:
        if severity == "error":
            self.has_errors = True
        agg_scope = (
            group_key
            if group_key is not None
            else (column if column is not None else path)
        )
        bucket_key = (code, column, agg_scope)
        bucket = self._buckets.get(bucket_key)
        if bucket is None:
            if len(self._buckets) >= self.max_issues:
                self.truncated = True
                return
            bucket = _IssueBucket(
                code=code,
                severity=severity,
                title=title,
                message=message,
                path=path,
                suggestion=suggestion,
                column=column,
                row=row,
                dtype=dtype,
            )
            self._buckets[bucket_key] = bucket

        bucket.count += count
        if (
            row is not None
            and len(bucket.sample_rows) < 5
            and row not in bucket.sample_rows
        ):
            bucket.sample_rows.append(row)
        if self.include_values and has_raw_value and len(bucket.sample_values) < 5:
            preview = repr(raw_value)
            if len(preview) > 64:
                preview = preview[:61] + "..."
            bucket.sample_values.append(preview)

    def build_report(self) -> DiagnosticReport:
        issues = tuple(
            DiagnosticIssue(
                code=b.code,
                severity=b.severity,
                title=b.title,
                message=b.message,
                path=b.path,
                suggestion=b.suggestion,
                count=b.count,
                column=b.column,
                row=b.row,
                dtype=b.dtype,
                sample_rows=tuple(b.sample_rows),
                sample_values=tuple(b.sample_values),
            )
            for b in self._buckets.values()
        )
        summary = TransformationSummary(
            nan_to_null=self.nan_to_null,
            nat_to_null=self.nat_to_null,
            na_to_null=self.na_to_null,
            inf_to_null=self.inf_to_null,
            inf_to_string=self.inf_to_string,
            timestamps_converted=self.timestamps_converted,
            timedeltas_converted=self.timedeltas_converted,
            periods_converted=self.periods_converted,
            integers_unsafe_for_js=self.integers_unsafe_for_js,
            integers_stringified_for_js=self.integers_stringified_for_js,
            dropped_index_labels=self.dropped_index_labels,
            objects_visited=self.objects_visited,
        )
        return DiagnosticReport(
            issues=issues,
            transformations=summary,
            dtypes=dict(self.dtypes),
            converted_types=dict(self.converted_types),
            truncated=self.truncated,
            _has_errors=self.has_errors,
        )
