"""Tests for framesafe.testing helpers and the framesafe CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from framesafe import SerializationPolicy
from framesafe.cli import main
from framesafe.config import JS_MAX_SAFE_INTEGER
from framesafe.testing import assert_json_safe


def test_assert_json_safe_passes_and_fails_with_clear_doctor_output() -> None:
    df_ok = pd.DataFrame(
        {
            "id": [np.int64(1), np.int64(2)],
            "score": pd.Series([0.1, 0.2], dtype="float32"),
        }
    )
    report = assert_json_safe(df_ok)
    assert report.is_serializable is True

    bad_payload = {
        "score": float("nan"),
        "complex_val": 1 + 2j,
        "secret_obj": object(),
    }
    with pytest.raises(AssertionError) as exc_info:
        assert_json_safe(bad_payload)
    msg = str(exc_info.value)
    assert "FrameSafe Doctor" in msg
    assert "FS001" in msg
    assert "$['complex_val']" in msg

    with pytest.raises(AssertionError, match="strict warning"):
        assert_json_safe(
            {"id": JS_MAX_SAFE_INTEGER + 10},
            strict_warnings=True,
        )

    # Truncated warnings past max_issues still fail strict_warnings=True.
    with pytest.raises(AssertionError, match="strict warning"):
        assert_json_safe(
            {
                "ts": pd.Timestamp("2026-01-01T00:00:00Z"),
                "warn": float("nan"),
            },
            strict_warnings=True,
            max_issues=1,
        )

    with pytest.raises(AssertionError, match="max_output_bytes"):
        assert_json_safe(
            {"text": "x" * 100},
            policy=SerializationPolicy(max_output_bytes=32),
        )


def test_cli_check_json_and_csv_formats_and_exit_codes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    good_json = tmp_path / "good.json"
    good_json.write_text('{"id": [1, 2], "ok": true}', encoding="utf-8")

    code = main(["check", str(good_json)])
    out = capsys.readouterr().out
    assert code == 0
    assert "serializable=True" in out

    dirty_json = tmp_path / "dirty.json"
    dirty_json.write_text('{"score": NaN, "inf": Infinity}', encoding="utf-8")

    # Under default policy (null conversion), dirty JSON converts cleanly.
    code_default = main(["check", str(dirty_json), "--format", "json"])
    parsed_default = json.loads(capsys.readouterr().out)
    assert code_default == 0
    assert parsed_default["transformations"]["nan_to_null"] == 1
    assert parsed_default["transformations"]["inf_to_null"] == 1

    # Under strict policy overrides, exit code is 1 and issues report errors.
    code_strict = main(
        [
            "check",
            str(dirty_json),
            "--format",
            "json",
            "--policy",
            "nan_mode=error,inf_mode=error",
        ]
    )
    parsed_strict = json.loads(capsys.readouterr().out)
    assert code_strict == 1
    assert parsed_strict["is_serializable"] is False
    assert parsed_strict["error_count"] == 2

    csv_file = tmp_path / "sample.csv"
    pd.DataFrame({"val": [1.0, np.nan], "tx_id": [1, JS_MAX_SAFE_INTEGER + 1]}).to_csv(
        csv_file, index=False
    )
    policy_file = tmp_path / "policy.json"
    policy_file.write_text('{"js_safe_integers": "error"}', encoding="utf-8")

    code_csv = main(["check", str(csv_file), "--policy", str(policy_file)])
    out_csv = capsys.readouterr().out
    assert code_csv == 1
    assert "FS003" in out_csv


def test_cli_check_parquet_and_error_cases(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    parquet_path = tmp_path / "data.parquet"
    parquet_path.write_bytes(b"PAR1")

    def _fake_read_parquet(path: Path) -> pd.DataFrame:
        assert path == parquet_path
        return pd.DataFrame({"score": [1.0, np.inf]})

    monkeypatch.setattr(pd, "read_parquet", _fake_read_parquet)
    code_pq = main(
        [
            "check",
            str(parquet_path),
            "--format",
            "json",
            "--policy",
            '{"inf_mode": "error"}',
        ]
    )
    parsed = json.loads(capsys.readouterr().out)
    assert code_pq == 1
    assert parsed["is_serializable"] is False
    assert any(i["code"] == "FS005" for i in parsed["issues"])

    def _missing_engine(_path: Any) -> pd.DataFrame:
        raise ImportError("Unable to find a usable engine")

    monkeypatch.setattr(pd, "read_parquet", _missing_engine)
    code_missing_pq = main(["check", str(parquet_path)])
    err_out = capsys.readouterr().err
    assert code_missing_pq == 2
    assert "pyarrow" in err_out

    bad_ext = tmp_path / "notes.txt"
    bad_ext.write_text("hi", encoding="utf-8")
    assert main(["check", str(bad_ext)]) == 2
    assert "Unsupported file extension" in capsys.readouterr().err


def test_cli_detects_duplicate_json_keys_and_strict_json_constants(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    dup_json = tmp_path / "dup.json"
    dup_json.write_text(
        '{"a": 1, "a": 2, "nested": [{"k": 10, "k": 20}]}',
        encoding="utf-8",
    )
    code_dup = main(["check", str(dup_json), "--format", "json"])
    parsed_dup = json.loads(capsys.readouterr().out)
    assert code_dup == 1
    assert parsed_dup["is_serializable"] is False
    fs004_issues = [i for i in parsed_dup["issues"] if i["code"] == "FS004"]
    assert len(fs004_issues) == 2

    non_rfc = tmp_path / "non_rfc.json"
    non_rfc.write_text('{"score": NaN, "inf": Infinity}', encoding="utf-8")

    # Permissive input parsing passes default null-conversion check.
    assert main(["check", str(non_rfc)]) == 0
    capsys.readouterr()

    # --strict-json rejects NaN / Infinity tokens during JSON input parsing.
    code_strict = main(["check", str(non_rfc), "--strict-json", "--format", "json"])
    parsed_strict = json.loads(capsys.readouterr().out)
    assert code_strict == 1
    assert parsed_strict["is_serializable"] is False
    assert {i["code"] for i in parsed_strict["issues"]} >= {"FS002", "FS005"}
