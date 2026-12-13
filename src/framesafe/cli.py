"""Command-line interface for FrameSafe Doctor."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from .config import SerializationPolicy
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


def _load_payload(path: Path) -> Any:
    """Load payload data from a .json, .csv, or .parquet file."""
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".parquet":
        try:
            return pd.read_parquet(path)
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
        help="Include redacted value previews in diagnostic output.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for ``framesafe``."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "check":
        try:
            policy = _parse_policy_spec(args.policy)
            payload = _load_payload(Path(args.path))
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2

        report = inspect(
            payload,
            policy=policy,
            max_issues=args.max_issues,
            include_values=args.include_values,
        )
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
