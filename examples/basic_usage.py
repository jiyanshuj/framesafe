"""Basic usage and FrameSafe Doctor diagnostics example."""

from __future__ import annotations

import numpy as np
import pandas as pd

from framesafe import (
    JS_MAX_SAFE_INTEGER,
    NonFiniteValueError,
    SerializationPolicy,
    dumps,
    inspect,
    serialize,
    serialize_with_report,
)


def main() -> None:
    df = pd.DataFrame(
        {
            "name": ["Alex", "John"],
            "score": [95.5, float("nan")],
            "limit": [np.inf, -np.inf],
            "tx_id": [42, JS_MAX_SAFE_INTEGER + 10],
            "updated_at": [pd.Timestamp("2026-05-01T09:15:00Z"), pd.NaT],
        }
    )

    print("1. Inspect payload with FrameSafe Doctor:")
    report = inspect(df)
    report.print()

    print("\n2. Serialize with transformation report:")
    result = serialize_with_report(df)
    print("Records:", result.data)
    print("NaNs converted to null:", result.report.transformations.nan_to_null)
    print("Unsafe JS integers:", result.report.transformations.integers_unsafe_for_js)

    print("\n3. Strict JSON string:")
    print(dumps(df, indent=2))

    browser_policy = SerializationPolicy(
        inf_mode="null",
        js_safe_integers="stringify",
        datetime_mode="iso",
    )
    print("\n4. Browser-safe integer stringification:")
    print(serialize(df, policy=browser_policy))

    try:
        dumps(df, inf_mode="error")
    except NonFiniteValueError as exc:
        print(f"\n5. Strict inf_mode='error' caught: {exc}")


if __name__ == "__main__":
    main()
