# Architecture Design (`bladder_cure_grad`)

## 1. Directed Acyclic Subpackage Graph

All domain modules reside under `src/bladder_cure_grad/` and interact solely through public `__init__.py`, `contracts.py`, and `service.py` interfaces:

1. `press_cycle_in` (no internal dependencies): Validates cycle timestamps against active press windows, tracks padding slots, and builds deterministic micro-batch chunks.
2. `vulcan_ledger_wal` (no internal dependencies): Manages SQLite WAL persistence (`BEGIN IMMEDIATE`), policy versions, model weight checkpoints, idempotent batch receipts, and retraction freeze propagation.
3. `cavity_zero_mask` (`press_cycle_in`, `vulcan_ledger_wal`): Applies versioned probe scaling, separates sentinel/non-finite readings, masks padding slots to zero contribution, and computes anchor-shifted variance.
4. `thermal_exact_red` (`cavity_zero_mask`, `vulcan_ledger_wal`): Performs canonical sample ordering and `1e-8` fixed-scale integer accumulation across cavities and shards.
5. `cure_eta_accum` (`thermal_exact_red`, `vulcan_ledger_wal`): Evaluates piecewise heat-equivalent reaction gradients, sums micro-batch gradients before unified normalization, applies L2 norm clipping, and computes versioned step decay.
6. `undercure_arbiter` (`cure_eta_accum`, `thermal_exact_red`, `vulcan_ledger_wal`): Gates under-cured press batches, separates slow-heating thick-shoulder long-tail cavities (down-weighted) from faulty probes (quarantined), and validates cross-batch parity.
7. `cure_audit_trail` (`press_cycle_in`, `cavity_zero_mask`, `thermal_exact_red`, `cure_eta_accum`, `undercure_arbiter`, `vulcan_ledger_wal`): Coordinates end-to-end batch commit, reconciliation diffs, rollback freeze propagation, and audit log queries.
8. `retraction_reconcile` (`press_cycle_in`, `cavity_zero_mask`, `thermal_exact_red`, `cure_eta_accum`, `undercure_arbiter`, `vulcan_ledger_wal`): At the retraction entry, curates abnormal spikes, replays the clean frozen suffix from the restored checkpoint, verifies arbitrary-split parity against the one-shot clean settlement, maintains the under-cure warning board, and executes budget-adjudicated, idempotent, revision-fenced recovery scopes via the WAL `recovery_runs`/`batch_sources` tables.
9. `cavity_fuzz_bench` (`press_cycle_in` .. `cure_audit_trail`, `retraction_reconcile`): Runs five-way numerical equivalence checks and linear `O(N)` memory/throughput benchmarks via `tracemalloc`.

## 2. Version Propagation & Freeze Invariant

Policy snapshots issued by `vulcan_ledger_wal` propagate through normalization (`cavity_zero_mask`), exact reduction (`thermal_exact_red`), and gradient stepping (`cure_eta_accum`) into `undercure_arbiter` and `cure_audit_trail`. Any version mismatch or post-rollback commit attempt is intercepted and marked `frozen`, preserving deterministic checkpoint recovery.
