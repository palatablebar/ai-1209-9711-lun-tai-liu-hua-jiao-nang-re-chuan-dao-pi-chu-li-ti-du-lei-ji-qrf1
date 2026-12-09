> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# Bladder Cure Gradient Alignment (`bladder_cure_grad`)

Pure Python 3.11 standard-library engine for tire curing press bladder steam/nitrogen thermal conduction batch processing, equivalent cure degree gradient accumulation, and under-cure interception.

## Quick Start

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
PYTHONPATH=src python3 -m bladder_cure_grad.cli demo
PYTHONPATH=src python3 -m bladder_cure_grad.cli recovery-demo
PYTHONPATH=src python3 -m bladder_cure_grad.cli bench --items 1500 --batch-size 50
PYTHONPATH=src python3 -m bladder_cure_grad.cli fault-replay
PYTHONPATH=src python3 -m bladder_cure_grad.cli serve --host 0.0.0.0 --port 8000
```

Retraction reconciliation can also be driven over HTTP:

```bash
curl -s -X POST http://127.0.0.1:8000/api/v1/vulcan/policies/rollback \
  -H 'Content-Type: application/json' \
  -d '{"retract_batch_id":"bad-batch","reconcile":true}'
curl -s -X POST http://127.0.0.1:8000/api/v1/vulcan/recovery/reconcile \
  -H 'Content-Type: application/json' -d '{"retract_batch_id":"bad-batch"}'
curl -s http://127.0.0.1:8000/api/v1/vulcan/warnings
```

## Container Deployment

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18400/healthz
```

## Subpackages

- `press_cycle_in`: Curing press steam/nitrogen telemetry ingestion, time-window gating, padding marking, and micro-batch chunking.
- `cavity_zero_mask`: Thermal probe scaling, missing sentinel isolation, zero-contribution padding mask, and shifted moment statistics.
- `thermal_exact_red`: Canonical sample-key ordering and fixed-scale `1e-8` compensated integer summation across press cavities.
- `cure_eta_accum`: Piecewise Arrhenius heat-equivalent gradient accumulation, L2 norm clipping, and versioned step decay.
- `undercure_arbiter`: Under-cure equivalent threshold gate, outlier cavity down-weighting/quarantine, and cross-batch parity check.
- `vulcan_ledger_wal`: SQLite WAL curing policy version ledger, checkpoint snapshots, idempotent commits, and optimistic-lock rollback.
- `cure_audit_trail`: Pre/post parity reconciliation summary, audit trail persistence, and rollback/retraction freeze propagation.
- `retraction_reconcile`: Retraction-entry recompute reconciliation — deterministic abnormal-spike curation, clean-settlement replay from the restored checkpoint, arbitrary-split parity against the one-shot clean settlement, under-cure warning updates, idempotent fenced recovery runs, and budget-adjudicated restore scope (time/peak-memory caps).
- `cavity_fuzz_bench`: Five-way execution parity verifier and linear `O(N)` `tracemalloc` benchmark runner.
