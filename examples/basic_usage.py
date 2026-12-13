"""Basic usage example for FrameSafe."""

from __future__ import annotations

import numpy as np
import pandas as pd

from framesafe import (
    NonFiniteValueError,
    SerializationPolicy,
    dumps,
    serialize,
)


def main() -> None:
    df = pd.DataFrame(
        {
            "name": ["Alex", "John"],
            "score": [95.5, float("nan")],
            "limit": [np.inf, -np.inf],
            "updated_at": [pd.Timestamp("2026-05-01T09:15:00Z"), pd.NaT],
        }
    )

    print("JSON-compatible records:")
    print(serialize(df))

    print("\nStrict JSON string:")
    print(dumps(df, indent=2))

    epoch_policy = SerializationPolicy(inf_mode="string", datetime_mode="epoch_ms")
    print("\nWith custom SerializationPolicy:")
    print(dumps(df, policy=epoch_policy, indent=2))

    try:
        dumps(df, inf_mode="error")
    except NonFiniteValueError as exc:
        print(f"\nStrict inf_mode='error' caught: {exc}")


if __name__ == "__main__":
    main()
