"""Command-line interface for FrameSafe Doctor."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from .config import SerializationPolicy
from .diagnostics.report import DiagnosticIssue, DiagnosticReport
from .serializer import dumps, inspect

_POLICY_FIELDS = {
    "inf_mode",
    "nan_mode",
    "datetime_mode",
    "js_safe_integers",
    "float32_mode",
    "decimal_mode",
    "bytes_mode",
    "index",
    "multiindex_mode",
    "multiindex_sep",
    "max_depth",
    "max_objects",
    "max_output_bytes",
}
_INT_POLICY_FIELDS = {"max_depth", "max_objects", "max_output_bytes"}


def _coerce_policy_value(key: str, raw: str) -> Any:
    if key in _INT_POLICY_FIELDS:
        if raw.lower() in {"none", "null"}:
            return None
        try:
            return int(raw)
        except ValueError as exc:
            raise ValueError(
                f"Policy field {key!r} expects an integer or 'none', got {raw!r}."
            ) from exc
    return raw


def _parse_policy_spec(spec: str | None) -> SerializationPolicy:
    """Parse ``--policy`` from JSON string, JSON file path, or key=value pairs."""
    if spec is None or not spec.strip():
        return SerializationPolicy()

    stripped = spec.strip()
    raw_dict: dict[str, Any]
    candidate_path = Path(stripped)

    if stripped.startswith("{"):
        parsed = json.loads(stripped)
        if not isinstance(parsed, dict):
            raise ValueError("--policy JSON value must be an object.")
        raw_dict = parsed
    elif candidate_path.is_file():
        parsed = json.loads(candidate_path.read_text(encoding="utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError(
                f"Policy file {candidate_path} must contain a JSON object."
            )
        raw_dict = parsed
    else:
        raw_dict = {}
        for item in stripped.split(","):
            token = item.strip()
            if not token:
                continue
            if "=" not in token:
                raise ValueError(
                    "Invalid --policy entry "
                    f"{token!r}. Expected key=value pairs, a JSON object string, "
                    "or a path to a .json policy file."
                )
            key, value = token.split("=", 1)
            key = key.strip()
            raw_dict[key] = _coerce_policy_value(key, value.strip())

    unknown = sorted(set(raw_dict) - _POLICY_FIELDS)
    if unknown:
        raise ValueError(
            f"Unknown policy option(s): {', '.join(unknown)}. "
            f"Supported fields: {', '.join(sorted(_POLICY_FIELDS))}."
        )
    return SerializationPolicy(**raw_dict)


def _load_json_with_diagnostics(
    text: str,
    *,
    strict_json: bool,
) -> tuple[Any, list[DiagnosticIssue]]:
    """Parse JSON while detecting duplicate keys and optional strict constants."""
    dup_counts: dict[str, int] = {}
    const_counts: dict[str, int] = {}

    def _object_pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                dup_counts[k] = dup_counts.get(k, 1) + 1
            out[k] = v
        return out

    def _reject_constant(token: str) -> float:
        const_counts[token] = const_counts.get(token, 0) + 1
        return float(token)

    loads_kwargs: dict[str, Any] = {"object_pairs_hook": _object_pairs_hook}
    if strict_json:
        loads_kwargs["parse_constant"] = _reject_constant

    data = json.loads(text, **loads_kwargs)

    issues: list[DiagnosticIssue] = []
    for dup_key, count in dup_counts.items():
        issues.append(
            DiagnosticIssue(
                code="FS004",
                severity="error",
                title="Duplicate JSON key",
                message=(
                    f"Duplicate key {dup_key!r} detected in JSON input before "
                    "conversion."
                ),
                path="$",
                suggestion=(
                    "Remove or rename duplicate JSON keys so values are not "
                    "silently overwritten."
                ),
                count=count,
            )
        )
    for token, count in const_counts.items():
        is_nan = token == "NaN"
        issues.append(
            DiagnosticIssue(
                code="FS002" if is_nan else "FS005",
                severity="error",
                title="Non-standard JSON token",
                message=(
                    f"Non-RFC-8259 JSON token {token!r} rejected under --strict-json."
                ),
                path="$",
                suggestion=(
                    "Replace NaN/Infinity tokens with null or string values in the "
                    "source JSON, or omit --strict-json for permissive inspection."
                ),
                count=count,
            )
        )
    return data, issues


def _merge_pre_issues(
    report: DiagnosticReport,
    pre_issues: list[DiagnosticIssue],
    *,
    max_issues: int,
) -> DiagnosticReport:
    if not pre_issues:
        return report
    combined = list(pre_issues) + list(report.issues)
    truncated = report.truncated or len(combined) > max_issues
    retained = tuple(combined[:max_issues])
    pre_errors = sum(1 for i in pre_issues if i.severity == "error")
    pre_warnings = sum(1 for i in pre_issues if i.severity == "warning")
    pre_infos = sum(1 for i in pre_issues if i.severity == "info")
    pre_affected = sum(i.count for i in pre_issues)
    return DiagnosticReport(
        issues=retained,
        transformations=report.transformations,
        dtypes=report.dtypes,
        converted_types=report.converted_types,
        truncated=truncated,
        _has_errors=(not report.is_serializable) or pre_errors > 0,
        _has_warnings=report.has_warnings or pre_warnings > 0,
        _total_error_count=report.total_error_count + pre_errors,
        _total_warning_count=report.total_warning_count + pre_warnings,
        _total_info_count=report.total_info_count + pre_infos,
        _total_affected_count=report.total_affected_count + pre_affected,
    )


def _load_payload(
    path: Path,
    *,
    strict_json: bool = False,
) -> tuple[Any, list[DiagnosticIssue]]:
    """Load payload data from a .json, .csv, or .parquet file."""
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".json":
        return _load_json_with_diagnostics(
            path.read_text(encoding="utf-8"),
            strict_json=strict_json,
        )
    if suffix == ".csv":
        return pd.read_csv(path), []
    if suffix == ".parquet":
        try:
            return pd.read_parquet(path), []
        except ImportError as exc:
            raise ImportError(
                "Reading .parquet files requires pyarrow or fastparquet. "
                "Install one with: pip install pyarrow"
            ) from exc

    raise ValueError(
        f"Unsupported file extension {suffix!r} for {path}. "
        "Supported extensions: .json, .csv, .parquet."
    )


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser for ``framesafe``."""
    parser = argparse.ArgumentParser(
        prog="framesafe",
        description="FrameSafe Doctor — JSON serialization safety checks.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    check_parser = subparsers.add_parser(
        "check",
        help="Inspect a .json, .csv, or .parquet payload with FrameSafe Doctor.",
    )
    check_parser.add_argument(
        "path",
        help="Path to the .json, .csv, or .parquet file to inspect.",
    )
    check_parser.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        dest="output_format",
        help="Output format (default: text).",
    )
    check_parser.add_argument(
        "--policy",
        default=None,
        help=(
            "Policy overrides as key=value pairs (e.g. 'inf_mode=error,"
            "js_safe_integers=error'), inline JSON object, or path to a .json file."
        ),
    )
    check_parser.add_argument(
        "--max-issues",
        type=int,
        default=100,
        help="Maximum diagnostic issues to collect (default: 100).",
    )
    check_parser.add_argument(
        "--include-values",
        action="store_true",
        help=(
            "Include truncated repr() value previews (up to 64 chars, not redacted)."
        ),
    )
    check_parser.add_argument(
        "--strict-json",
        action="store_true",
        help=(
            "Reject non-RFC-8259 JSON constants (NaN/Infinity/-Infinity) when "
            "parsing .json files (default is permissive so Doctor can inspect them)."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for ``framesafe``."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "check":
        if isinstance(args.max_issues, bool) or args.max_issues < 1:
            print(
                f"Error: Invalid --max-issues {args.max_issues!r}. "
                "Expected an integer >= 1.",
                file=sys.stderr,
            )
            return 2
        try:
            policy = _parse_policy_spec(args.policy)
            payload, pre_issues = _load_payload(
                Path(args.path),
                strict_json=args.strict_json,
            )
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2

        report = inspect(
            payload,
            policy=policy,
            max_issues=args.max_issues,
            include_values=args.include_values,
        )
        report = _merge_pre_issues(report, pre_issues, max_issues=args.max_issues)
        size_error: str | None = None
        if report.is_serializable and policy.max_output_bytes is not None:
            try:
                dumps(payload, policy=policy)
            except Exception as exc:
                size_error = str(exc)

        if args.output_format == "json":
            if size_error is None:
                print(report.to_json())
            else:
                payload_dict = report.to_dict()
                payload_dict["is_serializable"] = False
                payload_dict["max_output_bytes_error"] = size_error
                print(json.dumps(payload_dict, allow_nan=False, indent=2))
        else:
            print(report.format())
            if size_error is not None:
                print(f"Error: {size_error}")

        return 0 if (report.is_serializable and size_error is None) else 1

    return 2  # pragma: no cover


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
