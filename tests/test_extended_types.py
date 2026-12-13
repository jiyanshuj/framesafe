"""Tests for Task 3 built-in Python/API types and custom type handlers."""

from __future__ import annotations

import base64
import dataclasses
import datetime
import decimal
import enum
import pathlib
import threading
import uuid

import numpy as np
import pandas as pd
import pytest
from pydantic import (
    BaseModel,
    ConfigDict,
    computed_field,
    field_serializer,
    model_serializer,
)

from framesafe import (
    JS_MAX_SAFE_INTEGER,
    FrameSafeError,
    MaxDepthExceededError,
    MissingValueError,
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


def test_pydantic_models_never_bypass_safety_policies_or_custom_handlers() -> None:
    ts = datetime.datetime(2026, 5, 1, 12, 30, 0, tzinfo=datetime.timezone.utc)

    class _Inner(BaseModel):
        score: float
        ratio: float
        price: decimal.Decimal
        raw: bytes
        created_at: datetime.datetime

    class _Outer(BaseModel):
        inner: _Inner
        note: str

    sample = _Outer(
        inner=_Inner(
            score=float("nan"),
            ratio=float("inf"),
            price=decimal.Decimal("12.50"),
            raw=b"hello",
            created_at=ts,
        ),
        note="ok",
    )

    with pytest.raises(MissingValueError):
        serialize(sample, nan_mode="error")
    with pytest.raises(NonFiniteValueError):
        serialize(sample, inf_mode="error")
    with pytest.raises(UnsupportedTypeError):
        serialize(sample, bytes_mode="error")

    res = serialize_with_report(
        sample,
        inf_mode="string",
        decimal_mode="float",
        bytes_mode="base64",
        datetime_mode="epoch_ms",
    )
    assert res.data == {
        "inner": {
            "score": None,
            "ratio": "Infinity",
            "price": 12.5,
            "raw": base64.b64encode(b"hello").decode("ascii"),
            "created_at": int(ts.timestamp() * 1000),
        },
        "note": "ok",
    }
    assert "_Outer" in res.report.converted_types
    assert "_Inner" in res.report.converted_types
    assert res.report.transformations.nan_to_null == 1
    assert res.report.transformations.inf_to_string == 1
    assert res.report.transformations.timestamps_converted == 1

    # Nested Pydantic model can be overridden with a custom type handler
    custom_res = serialize(
        sample,
        policy=SerializationPolicy(
            type_handlers={_Inner: lambda m: {"override_price": m.price}}
        ),
    )
    assert custom_res == {
        "inner": {"override_price": "12.50"},
        "note": "ok",
    }

    # max_depth catches deeply nested BaseModels consistently
    with pytest.raises(MaxDepthExceededError):
        serialize(sample, max_depth=1)

    # Custom @field_serializer / @computed_field / @model_serializer outputs
    # still obey FrameSafe policies.
    class _WithFieldSerializer(BaseModel):
        raw_val: float
        tag: int

        @field_serializer("tag")
        def _ser_tag(self, v: int) -> decimal.Decimal:
            return decimal.Decimal(f"{v}.25")

        @computed_field  # type: ignore[prop-decorator]
        @property
        def payload_bytes(self) -> bytes:
            return b"abc"

    fs_model = _WithFieldSerializer(raw_val=float("inf"), tag=4)
    assert serialize(fs_model, decimal_mode="float") == {
        "raw_val": None,
        "tag": 4.25,
        "payload_bytes": base64.b64encode(b"abc").decode("ascii"),
    }
    with pytest.raises(NonFiniteValueError):
        serialize(fs_model, inf_mode="error")
    with pytest.raises(UnsupportedTypeError):
        serialize(fs_model, bytes_mode="error")

    class _WithModelSerializer(BaseModel):
        val: float

        @model_serializer
        def _ser_model(self) -> dict[str, object]:
            return {"custom": self.val}

    ms_model = _WithModelSerializer(val=float("nan"))
    assert serialize(ms_model) == {"custom": None}
    with pytest.raises(MissingValueError):
        serialize(ms_model, nan_mode="error")


def test_handler_recursion_exceptions_and_thread_safe_snapshot() -> None:
    # Handler producing a fresh object every time terminates at max_depth cleanly.
    policy_recursive = SerializationPolicy(
        max_depth=4,
        type_handlers={_CustomBox: lambda box: _CustomBox(box.value)},
    )
    with pytest.raises(MaxDepthExceededError):
        serialize(_CustomBox("loop"), policy=policy_recursive)

    # Broken custom handler propagates on serialize() and reports FS001 in inspect().
    def _boom(_box: _CustomBox) -> object:
        raise RuntimeError("SECRET_INTERNAL_DETAIL")

    broken_policy = SerializationPolicy(type_handlers={_CustomBox: _boom})
    with pytest.raises(RuntimeError, match="SECRET_INTERNAL_DETAIL"):
        serialize({"item": _CustomBox(1)}, policy=broken_policy)

    report = inspect({"item": _CustomBox(1), "ok": float("nan")}, policy=broken_policy)
    assert report.is_serializable is False
    fs001 = next(i for i in report.issues if i.code == "FS001")
    assert "SECRET_INTERNAL_DETAIL" not in fs001.message
    assert "RuntimeError" in fs001.message

    # Thread-safe global registry snapshot isolation:
    # mutations on another thread mid-traversal do not crash or change active handlers.
    class _OtherBox:
        def __init__(self, v: object) -> None:
            self.v = v

    started = threading.Event()
    mutated = threading.Event()

    def _slow_box_handler(box: _CustomBox) -> object:
        started.set()
        mutated.wait(timeout=2.0)
        return box.value

    def _concurrent_mutator() -> None:
        started.wait(timeout=2.0)
        register_type(_OtherBox, lambda o: o.v)
        unregister_type(_CustomBox)
        mutated.set()

    try:
        register_type(_CustomBox, _slow_box_handler)
        t = threading.Thread(target=_concurrent_mutator)
        t.start()
        # _CustomBox handler started before mutator unregistered it;
        # _OtherBox was registered mid-traversal so snapshot does not see it.
        with pytest.raises(UnsupportedTypeError):
            serialize({"a": _CustomBox(_OtherBox(123))})
        t.join(timeout=2.0)
    finally:
        clear_registered_types()
