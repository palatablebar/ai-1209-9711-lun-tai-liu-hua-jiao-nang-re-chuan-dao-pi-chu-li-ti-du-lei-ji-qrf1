"""Command-line interface for bladder_cure_grad diagnostics, benchmarks, and HTTP serving."""

import argparse
from dataclasses import asdict
import json
import os
import sys
from typing import Sequence

from .cavity_fuzz_bench.contracts import FaultReplayCase
from .cavity_fuzz_bench.service import CavityFuzzBenchRunner
from .cure_audit_trail.service import CureAuditCoordinator
from .http_api import create_http_server
from .press_cycle_in.contracts import CuringProbeSample, CycleWindowConfig
from .retraction_reconcile.contracts import RecoveryBudget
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
    cases.append(_recovery_reconcile_case())
    all_passed = all(c.passed for c in cases)
    return {
        "all_passed": all_passed,
        "cases": [asdict(c) for c in cases],
    }


def _recovery_scenario_samples(prefix: str, temp: float = 168.0, count: int = 16,
                               spikes: tuple[tuple[int, str, float], ...] = ()) -> list[CuringProbeSample]:
    """Deterministic multi-cavity nominal telemetry with optional injected spikes."""
    samples = [
        CuringProbeSample(
            sample_id=f"{prefix}-{idx:02d}",
            cavity_id=f"cav-{idx % 4}",
            channel="steam",
            cycle_ts_ms=1_700_000_000_000 + idx * 50,
            steam_temp_c=temp + ((idx % 3) - 1) * 0.7,
            nitrogen_mpa=2.0 + (idx % 2) * 0.08,
            bladder_flux=42.0 + (idx % 5),
            cure_target=0.9,
            duration_s=10.5,
        )
        for idx in range(count)
    ]
    for idx, field, value in spikes:
        base_sample = samples[idx]
        overrides = {
            "sample_id": base_sample.sample_id,
            "cavity_id": base_sample.cavity_id,
            "channel": base_sample.channel,
            "cycle_ts_ms": base_sample.cycle_ts_ms,
            "steam_temp_c": base_sample.steam_temp_c,
            "nitrogen_mpa": base_sample.nitrogen_mpa,
            "bladder_flux": base_sample.bladder_flux,
            "cure_target": base_sample.cure_target,
            "duration_s": base_sample.duration_s,
            "is_padding": base_sample.is_padding,
            field: value,
        }
        samples[idx] = CuringProbeSample(**overrides)
    return samples


def _recovery_reconcile_case() -> FaultReplayCase:
    """End-to-end retraction reconcile: clean parity, restore, idempotent retry."""
    base_ts = 1_700_000_000_000
    ledger = VulcanLedgerStore(":memory:")
    coord = CureAuditCoordinator(ledger)
    try:
        bad = _recovery_scenario_samples(
            "bad-drift", spikes=((1, "nitrogen_mpa", 11.8), (9, "nitrogen_mpa", 12.2), (5, "steam_temp_c", 232.0))
        )
        coord.process_and_commit(
            batch_id="rec-bad", press_id="press-A1", samples=bad,
            window_start_ms=base_ts, window_end_ms=base_ts + 5000,
        )
        coord.process_and_commit(
            batch_id="rec-shift-1", press_id="press-A1",
            samples=_recovery_scenario_samples("s1", temp=168.0),
            window_start_ms=base_ts, window_end_ms=base_ts + 5000,
        )
        coord.process_and_commit(
            batch_id="rec-shift-2", press_id="press-A1",
            samples=_recovery_scenario_samples("s2", temp=169.0),
            window_start_ms=base_ts, window_end_ms=base_ts + 5000,
        )
        cold = [
            CuringProbeSample(
                sample_id=f"rec-cold-{i}", cavity_id=f"cav-{i % 2}", channel="steam",
                cycle_ts_ms=base_ts + i * 50, steam_temp_c=142.0, nitrogen_mpa=1.5,
                bladder_flux=25.0, cure_target=0.9, duration_s=8.0,
            )
            for i in range(8)
        ]
        coord.process_and_commit(
            batch_id="rec-cold", press_id="press-A1", samples=cold,
            window_start_ms=base_ts, window_end_ms=base_ts + 5000,
        )
        ret = coord.retract_batch("rec-bad")
        report = coord.reconcile_retraction(
            "rec-bad", candidate_ids=tuple(ret["frozen_batches"]),
            budget=RecoveryBudget(max_elapsed_ms=30_000.0, max_peak_memory_kib=262_144.0),
        )
        assert not isinstance(report, dict)
        retry = coord.reconcile_retraction(
            "rec-bad", recovery_id=report.recovery_id,
            candidate_ids=tuple(ret["frozen_batches"]),
        )
        audit = coord.audit_report()
        ok = (
            report.reconciliation is not None
            and report.reconciliation.parity_passed
            and all(c.passed for c in report.reconciliation.split_cases)
            and set(report.applied_batch_ids) == {"rec-shift-1", "rec-shift-2", "rec-cold"}
            and report.within_budget
            and retry.status == "deduplicated"
            and retry.idempotent_replay
            and ledger.current_revision() == report.revision_after
            and audit.frozen_count == 0
            and audit.retracted_count == 1
            and any(w.batch_id == "rec-cold" and w.status in {"active", "updated"} for w in audit.warnings)
        )
        detail = (
            f"parity={report.reconciliation.parity_passed}, applied={len(report.applied_batch_ids)}, "
            f"retry={retry.status}, frozen={audit.frozen_count}, budget_ok={report.within_budget}"
        )
        return FaultReplayCase("retraction_reconcile", bool(ok), detail)
    except Exception as err:  # noqa: BLE001 - replay case records failure deterministically
        return FaultReplayCase("retraction_reconcile", False, f"{type(err).__name__}: {err}")
    finally:
        ledger.close()


def run_recovery_demo(db_path: str = ":memory:") -> dict:
    """Demonstrate the full retraction -> recompute reconciliation -> recovery flow."""
    base_ts = 1_700_000_000_000
    ledger = VulcanLedgerStore(db_path=db_path)
    coord = CureAuditCoordinator(ledger)
    try:
        bad = _recovery_scenario_samples(
            "bad-drift",
            spikes=((1, "nitrogen_mpa", 11.8), (9, "nitrogen_mpa", 12.2), (5, "steam_temp_c", 232.0)),
        )
        bad_rec = coord.process_and_commit(
            batch_id="shift-00-drift", press_id="press-A1", samples=bad,
            window_start_ms=base_ts, window_end_ms=base_ts + 5000,
        )
        shift_specs = [
            ("shift-01", 168.0, ()),
            ("shift-02", 169.5, ()),
            ("shift-04-spiked", 167.2, ((3, "nitrogen_mpa", 10.5), (11, "steam_temp_c", 228.0))),
        ]
        original_verdicts: dict[str, str] = {"shift-00-drift": bad_rec.verdict}
        for bid, temp, spikes in shift_specs:
            rec = coord.process_and_commit(
                batch_id=bid, press_id="press-A1",
                samples=_recovery_scenario_samples(bid, temp=temp, spikes=spikes),
                window_start_ms=base_ts, window_end_ms=base_ts + 5000,
            )
            original_verdicts[bid] = rec.verdict
        cold = [
            CuringProbeSample(
                sample_id=f"cold-{i}", cavity_id=f"cav-{i % 2}", channel="steam",
                cycle_ts_ms=base_ts + i * 50, steam_temp_c=142.0, nitrogen_mpa=1.5,
                bladder_flux=25.0, cure_target=0.9, duration_s=8.0,
            )
            for i in range(8)
        ]
        cold_rec = coord.process_and_commit(
            batch_id="shift-03-cold", press_id="press-A1", samples=cold,
            window_start_ms=base_ts, window_end_ms=base_ts + 5000,
        )
        original_verdicts["shift-03-cold"] = cold_rec.verdict

        retraction = coord.retract_batch("shift-00-drift")
        report = coord.reconcile_retraction(
            "shift-00-drift", candidate_ids=tuple(retraction["frozen_batches"])
        )
        retry = coord.reconcile_retraction(
            "shift-00-drift", recovery_id=report.recovery_id,
            candidate_ids=tuple(retraction["frozen_batches"]),
        )
        audit = coord.audit_report()
        state = ledger.get_state_summary()
        return {
            "incident": {
                "drifted_batch": "shift-00-drift",
                "original_verdicts": original_verdicts,
                "retraction": {k: v for k, v in retraction.items() if k != "recovery"},
            },
            "recovery": asdict(report),
            "retry": {
                "status": retry.status,
                "idempotent_replay": retry.idempotent_replay,
                "revision_after": retry.revision_after,
            },
            "audit_summary": {
                "frozen_count": audit.frozen_count,
                "retracted_count": audit.retracted_count,
                "warnings": [asdict(w) for w in audit.warnings],
                "batch_counts": state["batch_counts"],
                "revision": state["revision"],
                "weights": state["weights"],
            },
        }
    finally:
        ledger.close()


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

    recovery_p = sub.add_parser(
        "recovery-demo", aliases=["recover-demo", "reconcile-demo"],
        help="Run the retraction recompute-reconciliation and scoped recovery scenario",
    )
    recovery_p.add_argument("--db", default=":memory:", help="SQLite ledger path")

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

    if args.command in {"recovery-demo", "recover-demo", "reconcile-demo"}:
        out = run_recovery_demo(db_path=args.db)
        print(json.dumps(out, indent=2, ensure_ascii=False))
        recovery = out["recovery"]
        ok = bool(
            recovery["reconciliation"]["parity_passed"]
            and recovery["within_budget"]
            and out["retry"]["status"] == "deduplicated"
            and out["audit_summary"]["frozen_count"] == 0
        )
        return 0 if ok else 1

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
