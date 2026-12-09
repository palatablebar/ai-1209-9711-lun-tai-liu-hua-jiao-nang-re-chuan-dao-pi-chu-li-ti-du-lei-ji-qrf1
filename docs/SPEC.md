# Technical Specification (`bladder_cure_grad`)

## 1. Domain Scope

The system processes steam and nitrogen bladder internal-pressure and thermal-conduction telemetry across multi-cavity tire curing presses. It produces deterministic equivalent cure-degree gradient updates that remain numerically invariant across single-sample, micro-batch, full-batch, shuffled-order, and multi-cavity sharded execution.

## 2. Numerical & Policy Contracts

- **Window Gating**: Incoming telemetry records are admitted only within `[window_start_ms - allow_late_ms, window_end_ms]`. Future-dated or expired cycles are rejected before batching.
- **Padding Isolation**: Micro-batch alignment padding slots carry `is_padding=True`. They receive weight `0.0` and contribute zero to valid counts, moments, reductions, and gradient sums.
- **Sentinel & Non-Finite Isolation**: Missing probe sentinels (e.g. `-9999.0`, `None`) and non-finite values (`NaN`, `Inf`) are separated into diagnostic counters without entering statistical denominators. Zero-variance features clamp scale to `min_scale_floor`.
- **Fixed-Scale Exact Reduction**: Valid cavity residuals are sorted deterministically by `(cavity_id, channel, cycle_ts_ms, sample_id)` and accumulated on a `1e-8` integer grid with residual carry tracking.
- **Piecewise Heat-Equivalent Gradient**: Thermal increments follow a three-regime piecewise reaction response (sub-activation baseline, bounded exponential cure zone, and high-temperature cap) accumulated unnormalized across micro-batches prior to unified normalization and L2 clipping.
- **Version & Concurrency Semantics**: Every run binds to a monotonic `(policy_version, revision)` snapshot from SQLite WAL. Duplicate batch submissions with matching payload digests return `deduplicated` without advancing revision. Policy rollback or late batch retraction marks dependent checkpoints and superseded batches as `frozen`.

## 3. HTTP Endpoints

- `GET /healthz`: Liveness and active ledger status.
- `GET /routes`: Registered endpoint catalog.
- `GET /api/v1/vulcan/state`: Active policy version, revision, parameter vector, and step counter.
- `POST /api/v1/vulcan/batches`: Ingest, validate, accumulate, arbitrate, and commit a curing press batch.
- `POST /api/v1/vulcan/policies/rollback`: Roll back active curing policy or retract a committed batch, freezing superseded state.
- `GET /api/v1/vulcan/audit`: Reconciliation audit records and freeze status summary.
