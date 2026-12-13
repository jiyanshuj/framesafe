# Architecture & Roadmap Proposal

This document tracks FrameSafe's architectural evolution while preserving backward-compatible public APIs (`serialize()`, `dumps()`, `inspect()`, `serialize_with_report()`, `SerializationPolicy`, and `framesafe.integrations.fastapi`).

## 1. Core Traversal Engine & Adapter Registry

- **Implemented in `v0.3.x`:** Shared traversal and diagnostic engine across Pandas/NumPy/built-in extended types (`UUID`, `Decimal`, `Enum`, `set`/`frozenset`, `dataclass`, `Path`, `bytes`/`bytearray`, loaded Pydantic `BaseModel`), thread-safe global type registry (`register_type()` / `unregister_type()`) with per-traversal immutable snapshots, and vectorized DataFrame column fast paths in `src/framesafe/_vectorized.py`.
- **Planned future adapters:** Optional framework packages (`framesafe[polars]`, `framesafe[arrow]`, `framesafe[torch]`) loaded lazily only when imported, never forcing heavy runtime imports for ordinary dictionaries or DataFrames.
- **Safety guardrails for ML/distributed adapters:**
  - PyTorch/TensorFlow tensor adapters must require explicit CPU conversion or an opt-in flag rather than triggering silent GPU-to-CPU synchronization inside an API request thread.
  - Distributed DataFrames (e.g., PySpark) must require an explicit bounded row cap (`max_rows` / `take(n)`) rather than calling unbounded `.collect()`.

## 2. Consumer-Aware Output Profiles & Field-Level Policies

- Build `framesafe.policies` on top of `SerializationPolicy` with named presets:
  - `profile="browser"`: `js_safe_integers="stringify"`, `inf_mode="null"`, `datetime_mode="iso"`.
  - `profile="financial"`: strict `inf_mode="error"`, `nan_mode="error"`, `Decimal` formatted as exact strings (never `float`).
  - `profile="strict"`: `inf_mode="error"`, `nan_mode="error"`, `js_safe_integers="error"`.
- Support per-field / per-column overrides (e.g., `field_policies={"transaction_id": FieldPolicy(stringify_int=True)}`) inside the shared engine so `inspect()`, `serialize_with_report()`, and `dumps()` stay 100% consistent.

## 3. Optional `orjson` Backend *(Proposed)*

- Build on top of the existing dtype-vectorized DataFrame column paths (`src/framesafe/_vectorized.py`) with an optional `framesafe[orjson]` encoding backend when all policy checks pass (avoiding `orjson.OPT_NON_STR_KEYS` unless keys pass FrameSafe collision checks, and bypassing `orjson`'s silent `NaN`/`Inf -> null` behavior whenever `inf_mode="error"` or `nan_mode="error"` is active).

## 4. Bounded-Memory JSONL Streaming

- Add `framesafe.streaming.iter_jsonl(df, *, batch_size=10_000, policy=None)` yielding UTF-8 NDJSON chunks over DataFrame row slices (`df.iloc[start:end]`) so multi-million-row exports stay bounded in memory.
- For FastAPI `StreamingResponse`, document mid-stream failure semantics explicitly: once HTTP status `200` and initial bytes have been flushed, an error in batch $k$ cannot retroactively change the status code; support configurable `on_stream_error` strategies (abort stream cleanly vs. emit structured error trailer/log).

## 5. Observed Output Contract & Schema Drift Detection

- Add `framesafe.contracts.compare(baseline_payload, candidate_payload)` (and JSON Schema / Pydantic integration) to detect breaking output changes across ML model or API versions: removed fields, field type changes (e.g. `int -> str`), nullability introduction, and newly added fields.
- Explicitly position `compare()` as *observed payload schema drift detection* complementary to static OpenAPI (`oasdiff`) and Pydantic validation, rather than a formal proof over all unseen inputs.
