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
- `POST /api/v1/vulcan/policies/rollback`: Roll back active curing policy or retract a committed batch, freezing superseded state. Pass `"reconcile": true` with `retract_batch_id` to run retraction-entry recompute reconciliation in the same call.
- `GET /api/v1/vulcan/audit`: Reconciliation audit records and freeze status summary.
- `GET /api/v1/vulcan/warnings`: Under-cure warnings whose status tracks recomputation (`active`/`updated`/`cleared`/`retracted`).
- `POST /api/v1/vulcan/recovery/reconcile`: Recompute the frozen suffix after a retraction, curate abnormal spikes, verify arbitrary-split parity against the clean one-shot settlement, update warnings, and apply the budget-adjudicated recovery idempotently under the revision fence.
- `POST /api/v1/vulcan/recovery/plan`: Read-only plan (canonical reconciliation, split parity, and scope decision) without ledger writes.

## 4. Retraction Reconciliation & Recovery Contract

- **Retraction entry**: `CureAuditCoordinator.retract_batch(..., reconcile=True)` and `RetractionReconciler.recover(...)` are the two entry points; the plain retraction path keeps the historical freeze-only semantics.
- **Clean settlement**: The retracted wrong batch is excluded; retained raw sources of the frozen suffix are replayed in `created_seq` order from the restored checkpoint through the same ingestion/mask/exact-reduction/gradient/arbitration pipeline. A deterministic robust per-cavity MAD spike filter removes abnormal spikes before settlement and records every exclusion.
- **Split parity**: Single-item, micro-batch (3/8/16), padded, shuffled-order, and cavity-sharded topologies must reproduce the canonical clean settlement's reduction digests, verdicts, per-batch cure degrees, and final weights within `parity_tolerance` (`1e-7`; observed diffs are `0.0`).
- **Warnings**: Recomputed `undercure_blocked` verdicts raise/refresh under-cure warnings; batches recomputed above threshold clear prior active alerts; the retracted batch's alert is marked `retracted`.
- **Idempotency**: Each recovery carries a stable `recovery_id` and request digest persisted in `recovery_runs`; a repeated identical retry returns `deduplicated` and posts no checkpoints/revisions/audit events. Same id with a different digest is rejected.
- **Version fence**: Execution compares the plan's `(policy_version, expected_revision)` against the active ledger inside `BEGIN IMMEDIATE`; a policy publish or newer commit aborts the transaction with `RecoveryVersionFenceError` (an `OptimisticLockError`), so stale old results cannot overwrite a new process-version account.
- **Scope and budgets**: `RecoveryBudget` caps `max_elapsed_ms`, `max_peak_memory_kib`, `max_batches`, and `max_samples` (defaults mirror the production benchmark envelope; `BLADDER_RECOVERY_*` env overrides apply). The planner selects a deterministic prefix by linear cost, always extends through the last high-risk (possible under-cure) batch so no real under-cure alert is deferred silently, and reports measured elapsed/peak and any budget violations. A constrained tranche leaves the remainder `frozen` for a follow-up full recovery.
