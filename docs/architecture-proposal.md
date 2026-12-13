# Future Architecture Proposal

This document outlines the proposed architecture for FrameSafe's next evolution without changing current backward-compatible public APIs (`serialize()`, `dumps()`, `inspect()`, `serialize_with_report()`, `SerializationPolicy`, `FrameSafeResponse`).

## 1. Core Traversal Engine & Adapter Registry

- Extract a `Serializer` / `AdapterRegistry` layer under `framesafe.core` that maps Python/scientific types to deterministic conversion and inspection hooks.
- Built-in adapters (`pandas`, `numpy`, `builtin`) remain always available with zero extra dependencies.
- Optional adapters (`framesafe[polars]`, `framesafe[arrow]`, `framesafe[torch]`) register lazily only when imported, never forcing heavy runtime imports for ordinary dictionaries or DataFrames.
- **Safety guardrails for ML/distributed adapters:**
  - PyTorch/TensorFlow tensor adapters must require explicit CPU conversion or opt-in flag rather than triggering silent GPU-to-CPU synchronization inside an API request thread.
  - Distributed DataFrames (e.g., PySpark) must require an explicit bounded row cap (`max_rows` / `take(n)`) rather than calling unbounded `.collect()`.

## 2. Consumer-Aware Output Profiles & Field-Level Policies

- Build `framesafe.policies` on top of `SerializationPolicy` with named presets:
  - `profile="browser"`: `js_safe_integers="stringify"`, `inf_mode="null"`, `datetime_mode="iso"`.
  - `profile="financial"`: strict `inf_mode="error"`, `nan_mode="error"`, `Decimal` formatted as exact strings (never `float`).
  - `profile="strict"`: `inf_mode="error"`, `nan_mode="error"`, `js_safe_integers="error"`.
- Support per-field / per-column overrides (e.g., `field_policies={"transaction_id": FieldPolicy(stringify_int=True)}`) inside the shared engine so `inspect()`, `serialize_with_report()`, and `dumps()` stay 100% consistent.

## 3. High-Performance Vectorized Path & Optional `orjson` Backend

- Add dtype-specialized batch conversion for homogeneous DataFrame columns (`int64`, `float64` finite check via `np.isfinite`, `bool`, `datetime64`) to reduce Python per-cell overhead while keeping exact policy parity (only taking fast paths when no `FS002`/`FS003`/`FS005` policy rules would trigger, or counting vectorized).
- Add an optional `framesafe[orjson]` encoding backend (`orjson.OPT_NON_STR_KEYS` avoided unless keys are checked, and `orjson`'s silent `NaN`/`Inf -> null` behavior bypassed unless `inf_mode="null"` and `nan_mode="null"` are active).

## 4. Bounded-Memory JSONL Streaming

- Add `framesafe.streaming.iter_jsonl(df, *, batch_size=10_000, policy=None)` yielding UTF-8 NDJSON chunks over DataFrame row slices (`df.iloc[start:end]`) so multi-million-row exports stay bounded in memory.
- For FastAPI `StreamingResponse`, document mid-stream failure semantics explicitly: once HTTP status `200` and initial bytes have been flushed, an error in batch $k$ cannot retroactively change the status code; support configurable `on_stream_error` strategies (abort stream cleanly vs. emit structured error trailer/log).

## 5. Observed Output Contract & Schema Drift Detection

- Add `framesafe.contracts.compare(baseline_payload, candidate_payload)` (and JSON Schema / Pydantic integration) to detect breaking output changes across ML model or API versions: removed fields, field type changes (e.g. `int -> str`), nullability introduction, and newly added fields.
- Explicitly position `compare()` as *observed payload schema drift detection* complementary to static OpenAPI (`oasdiff`) and Pydantic validation, rather than a formal proof over all unseen inputs.
