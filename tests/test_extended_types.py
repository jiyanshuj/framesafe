"""Tests for Task 3 built-in Python/API types and custom type handlers."""

from __future__ import annotations

import base64
import dataclasses
import decimal
import enum
import pathlib
import uuid

import numpy as np
import pandas as pd
import pytest
from pydantic import BaseModel, ConfigDict

from framesafe import (
    JS_MAX_SAFE_INTEGER,
    FrameSafeError,
    NonFiniteValueError,
    SerializationPolicy,
    UnsafeIntegerError,
    UnsupportedTypeError,
    clear_registered_types,
    dumps,
    inspect,
    register_type,
    serialize,
    serialize_with_report,
    unregister_type,
)


class _Status(enum.Enum):
    OK = "ok"
    FAIL = "fail"


class _Priority(enum.IntEnum):
    LOW = 1
    HIGH = 2


@dataclasses.dataclass
class _Item:
    name: str
    score: float


class _ApiModel(BaseModel):
    uid: uuid.UUID
    price: decimal.Decimal


class _FrameModel(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    df: pd.DataFrame


class _CustomBox:
    def __init__(self, value: object) -> None:
        self.value = value


def test_builtin_api_types_and_doctor_reporting() -> None:
    uid = uuid.UUID("12345678-1234-5678-1234-567812345678")
    payload = {
        "uid": uid,
        "amount": decimal.Decimal("19.99"),
        "dec_nan": decimal.Decimal("NaN"),
        "dec_inf": decimal.Decimal("Infinity"),
        "status": _Status.OK,
        "priority": _Priority.HIGH,
        "tags": {"b", "a"},
        "frozen": frozenset([3, 1, 2]),
        "mixed_set": {1, "a"},
        "item": _Item(name="widget", score=float("nan")),
        "path": pathlib.Path("data/output.json"),
        "raw": b"hello",
        "np_raw": np.bytes_(b"world"),
        "model": _ApiModel(uid=uid, price=decimal.Decimal("42.50")),
        "frame_model": _FrameModel(df=pd.DataFrame({"x": [1, np.nan]})),
    }

    res = serialize_with_report(payload)
    assert res.data["uid"] == str(uid)
    assert res.data["amount"] == "19.99"
    assert res.data["dec_nan"] is None
    assert res.data["dec_inf"] is None
    assert res.data["status"] == "ok"
    assert res.data["priority"] == 2
    assert res.data["tags"] == ["a", "b"]
    assert res.data["frozen"] == [1, 2, 3]
    assert set(res.data["mixed_set"]) == {1, "a"}
    assert res.data["item"] == {"name": "widget", "score": None}
    assert res.data["path"] == str(pathlib.Path("data/output.json"))
    assert res.data["raw"] == base64.b64encode(b"hello").decode("ascii")
    assert res.data["np_raw"] == base64.b64encode(b"world").decode("ascii")
    assert res.data["model"] == {"uid": str(uid), "price": "42.50"}
    assert res.data["frame_model"] == {"df": [{"x": 1.0}, {"x": None}]}

    # Doctor reports converted types as well as issues
    assert res.report.is_serializable is True
    assert "UUID" in res.report.converted_types
    assert "Decimal" in res.report.converted_types
    assert "Path" in res.report.converted_types
    assert "_Item" in res.report.converted_types
    assert "_ApiModel" in res.report.converted_types
    assert any(i.code == "FS012" for i in res.report.issues)
    assert dumps(payload)


def test_decimal_float_mode_and_infinity() -> None:
    assert serialize(decimal.Decimal("12.5"), decimal_mode="float") == 12.5
    with pytest.raises(NonFiniteValueError):
        serialize(decimal.Decimal("1e500"), decimal_mode="float", inf_mode="error")


def test_policy_and_global_custom_type_handlers_are_subject_to_safety_policies() -> (
    None
):
    policy = SerializationPolicy(
        inf_mode="error",
        js_safe_integers="error",
        type_handlers={_CustomBox: lambda box: box.value},
    )
    assert serialize({"x": _CustomBox(42)}, policy=policy) == {"x": 42}

    with pytest.raises(NonFiniteValueError):
        serialize({"x": _CustomBox(float("inf"))}, policy=policy)

    with pytest.raises(UnsafeIntegerError):
        serialize({"x": _CustomBox(JS_MAX_SAFE_INTEGER + 5)}, policy=policy)

    # Self-returning handler hits circular reference / max_depth guard cleanly
    self_box = _CustomBox(None)
    self_box.value = self_box
    with pytest.raises(FrameSafeError):
        serialize(self_box, policy=policy)

    # Global register_type / unregister_type / clear_registered_types
    try:
        register_type(_CustomBox, lambda box: {"wrapped": box.value})
        assert serialize(_CustomBox("ok")) == {"wrapped": "ok"}
        report = inspect(_CustomBox("ok"))
        assert "_CustomBox" in report.converted_types

        # Policy-scoped register_type does not mutate base policy
        base = SerializationPolicy()
        scoped = register_type(
            _CustomBox, lambda box: f"scoped:{box.value}", policy=base
        )
        assert base.type_handlers is None
        assert serialize(_CustomBox("x"), policy=scoped) == "scoped:x"
    finally:
        unregister_type(_CustomBox)
        clear_registered_types()

    # After unregistering, unknown type still fails with UnsupportedTypeError + path
    with pytest.raises(UnsupportedTypeError, match=r"\$\['obj'\]"):
        serialize({"obj": _CustomBox("x")})
