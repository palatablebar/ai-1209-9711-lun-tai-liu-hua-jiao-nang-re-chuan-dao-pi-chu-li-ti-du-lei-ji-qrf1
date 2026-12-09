"""Command-line interface for bladder_cure_grad diagnostics, benchmarks, and HTTP serving."""

import argparse
from dataclasses import asdict
import json
import os
import sys
from typing import Sequence

from .cavity_fuzz_bench.service import CavityFuzzBenchRunner
from .cure_audit_trail.service import CureAuditCoordinator
from .http_api import create_http_server
from .press_cycle_in.contracts import CuringProbeSample, CycleWindowConfig
from .vulcan_ledger_wal.contracts import PolicySnapshot
from .vulcan_ledger_wal.service import VulcanLedgerStore


def run_demo(db_path: str = ":memory:") -> dict:
    """Execute end-to-end curing batch demo including nominal, under-cure, and rollback."""
    ledger = VulcanLedgerStore(db_path=db_path)
    coord = CureAuditCoordinator(ledger)
    runner = CavityFuzzBenchRunner()
    try:
        base_ts = 1_700_000_000_000
        nominal_samples = runner.generate_synthetic_samples(16, seed=12, base_ts_ms=base_ts)
        rec_ok = coord.process_and_commit(
            batch_id="demo-batch-nominal",
            press_id="press-A1",
            samples=nominal_samples,
            window_start_ms=base_ts,
            window_end_ms=base_ts + 5000,
        )

        cold_samples = [
            CuringProbeSample(
                sample_id=f"cold-{idx}",
                cavity_id=f"cav-{idx % 2}",
                channel="steam",
                cycle_ts_ms=base_ts + idx * 50,
                steam_temp_c=142.0,
                nitrogen_mpa=1.4,
                bladder_flux=22.0,
                cure_target=0.90,
                duration_s=8.0,
            )
            for idx in range(8)
        ]
        rec_blocked = coord.process_and_commit(
            batch_id="demo-batch-undercure",
            press_id="press-A1",
            samples=cold_samples,
            window_start_ms=base_ts,
            window_end_ms=base_ts + 5000,
        )

        v2 = PolicySnapshot(policy_version="vulcan-2026.2", revision=1, undercure_min_eq=0.80)
        coord.publish_policy(v2)
        coord.process_and_commit(
            batch_id="demo-batch-v2",
            press_id="press-A2",
            samples=nominal_samples[:8],
            window_start_ms=base_ts,
            window_end_ms=base_ts + 5000,
        )
        rollback_info = coord.rollback_policy("vulcan-2026.1")
        audit = coord.audit_report()
        parity = runner.verify_five_way_parity(
            nominal_samples,
            CycleWindowConfig(base_ts, base_ts + 5000, micro_batch_size=4, pad_to_multiple=True),
            ledger.active_policy(),
            ledger.latest_checkpoint(),
        )

        return {
            "nominal_batch": asdict(rec_ok),
            "undercure_gate": asdict(rec_blocked),
            "rollback": rollback_info,
            "five_way_parity_passed": parity.passed,
            "max_weight_diff": parity.max_weight_diff,
            "audit_summary": {
                "frozen_count": audit.frozen_count,
                "retracted_count": audit.retracted_count,
                "active_policy": audit.state_summary["policy_version"],
                "revision": audit.state_summary["revision"],
            },
        }
    finally:
        ledger.close()


def run_bench(items: int, batch_size: int) -> dict:
    """Run O(N) linear benchmark with tracemalloc peak memory reporting."""
    runner = CavityFuzzBenchRunner()
    report = runner.run_linear_benchmark(items=items, batch_size=batch_size)
    return asdict(report)


def run_fault_replay() -> dict:
    """Execute deterministic fault-replay and five-way parity suite."""
    runner = CavityFuzzBenchRunner()
    cases = runner.run_fault_replay()
    all_passed = all(c.passed for c in cases)
    return {
        "all_passed": all_passed,
        "cases": [asdict(c) for c in cases],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bladder_cure_grad",
        description="Tire curing press bladder thermal conduction batch gradient alignment CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_p = sub.add_parser("demo", help="Run nominal, under-cure interception, and rollback demo")
    demo_p.add_argument("--db", default=":memory:", help="SQLite ledger path")

    bench_p = sub.add_parser("bench", help="Run O(N) linear throughput and tracemalloc benchmark")
    bench_p.add_argument("--items", type=int, default=1500, help="Number of probe samples")
    bench_p.add_argument("--batch-size", type=int, default=50, help="Micro-batch size")

    sub.add_parser("fault-replay", aliases=["fuzz"], help="Run deterministic fault-replay checks")

    serve_p = sub.add_parser("serve", help="Start HTTP API server")
    serve_p.add_argument("--host", default="0.0.0.0", help="Bind host")
    serve_p.add_argument("--port", type=int, default=8000, help="Bind port")
    serve_p.add_argument(
        "--db",
        default=os.environ.get("BLADDER_DB_PATH") or ":memory:",
        help="SQLite WAL path",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        print(json.dumps(run_demo(db_path=args.db), indent=2, ensure_ascii=False))
        return 0

    if args.command == "bench":
        out = run_bench(items=args.items, batch_size=args.batch_size)
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return 0 if out["parity_ok"] else 1

    if args.command in {"fault-replay", "fuzz"}:
        out = run_fault_replay()
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return 0 if out["all_passed"] else 1

    if args.command == "serve":
        server = create_http_server(host=args.host, port=args.port, db_path=args.db)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            vulcan_app = getattr(server, "vulcan_app", None)
            if vulcan_app is not None:
                vulcan_app.close()
            server.server_close()
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
