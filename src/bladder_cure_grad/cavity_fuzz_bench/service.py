"""Five-way parity verification, linear O(N) bench, and deterministic fault replay."""

import math
import random
import time
import tracemalloc

from bladder_cure_grad.cavity_zero_mask.service import CavityZeroMasker
from bladder_cure_grad.cure_audit_trail.service import CureAuditCoordinator
from bladder_cure_grad.cure_eta_accum.service import CureEtaAccumulator
from bladder_cure_grad.press_cycle_in.contracts import CuringProbeSample, CycleWindowConfig
from bladder_cure_grad.press_cycle_in.service import PressCycleIngestor
from bladder_cure_grad.thermal_exact_red.service import FixedScaleThermalReducer
from bladder_cure_grad.vulcan_ledger_wal.contracts import CheckpointState, FrozenPolicyError, PolicySnapshot
from bladder_cure_grad.vulcan_ledger_wal.service import VulcanLedgerStore

from .contracts import BenchmarkReport, FaultReplayCase, FiveWayParityReport, ParityModeResult


class CavityFuzzBenchRunner:
    """Verifies five-way batch equivalence, linear O(N) scaling, and fault isolation."""

    def __init__(self) -> None:
        self._masker = CavityZeroMasker()
        self._reducer = FixedScaleThermalReducer()
        self._accumulator = CureEtaAccumulator()

    def generate_synthetic_samples(
        self, count: int, *, seed: int = 42, base_ts_ms: int = 1_700_000_000_000, temp_offset: float = 0.0
    ) -> list[CuringProbeSample]:
        """Generate reproducible multi-cavity curing telemetry samples."""
        rng = random.Random(seed)
        cavities = ("cav-A", "cav-B", "cav-C", "cav-D")
        channels = ("steam", "nitrogen")
        return [
            CuringProbeSample(
                sample_id=f"s-{idx:05d}",
                cavity_id=cavities[idx % len(cavities)],
                channel=channels[(idx // len(cavities)) % len(channels)],
                cycle_ts_ms=base_ts_ms + (idx * 50),
                steam_temp_c=166.0 + temp_offset + rng.uniform(-6.0, 9.0),
                nitrogen_mpa=1.85 + rng.uniform(-0.25, 0.35),
                bladder_flux=42.0 + rng.uniform(-5.0, 8.0),
                cure_target=0.92,
                duration_s=10.5,
                is_padding=False,
            )
            for idx in range(count)
        ]

    def _run_mode(
        self, mode_name: str, samples: list[CuringProbeSample], window_cfg: CycleWindowConfig,
        policy: PolicySnapshot, checkpoint: CheckpointState, *, micro_size: int,
        pad_to_multiple: bool, shard_count: int = 1,
    ) -> ParityModeResult:
        ingestor = PressCycleIngestor(window_cfg)
        plan = ingestor.ingest_batch(
            batch_id=f"parity-{mode_name}", press_id="press-01", policy_version=policy.policy_version,
            raw_samples=samples, micro_batch_size=micro_size, pad_to_multiple=pad_to_multiple,
        )
        if shard_count > 1:
            shard_plans = ingestor.split_by_cavity_shards(plan, shard_count=shard_count)
            shard_reds = [self._reducer.reduce_batch(self._masker.apply_mask(sp, policy), policy) for sp in shard_plans]
            reduction = self._reducer.merge_shard_outputs(plan.batch_id, plan.press_id, shard_reds, policy)
        else:
            reduction = self._reducer.reduce_batch(self._masker.apply_mask(plan, policy), policy)
        grad = self._accumulator.accumulate_and_step(reduction, checkpoint, policy, micro_chunk_size=micro_size)
        return ParityModeResult(
            mode_name=mode_name, valid_count=reduction.valid_count, total_temp_c=reduction.total_temp_c,
            batch_cure_eq=grad.batch_cure_eq, updated_weights=grad.updated_weights, reduction_digest=reduction.reduction_digest,
        )

    def verify_five_way_parity(
        self, samples: list[CuringProbeSample], window_cfg: CycleWindowConfig,
        policy: PolicySnapshot, checkpoint: CheckpointState, *, seed: int = 17, tolerance: float = 1e-10,
    ) -> FiveWayParityReport:
        """Compare single, micro-batch, full-batch, shuffled, and sharded topologies."""
        shuffled = list(samples)
        random.Random(seed).shuffle(shuffled)
        n = max(1, len(samples))
        modes = (
            self._run_mode("single_item", samples, window_cfg, policy, checkpoint, micro_size=1, pad_to_multiple=False),
            self._run_mode("micro_batch", samples, window_cfg, policy, checkpoint, micro_size=4, pad_to_multiple=True),
            self._run_mode("full_batch", samples, window_cfg, policy, checkpoint, micro_size=n, pad_to_multiple=False),
            self._run_mode("shuffled_order", shuffled, window_cfg, policy, checkpoint, micro_size=5, pad_to_multiple=True),
            self._run_mode("sharded_cavities", samples, window_cfg, policy, checkpoint, micro_size=6, pad_to_multiple=False, shard_count=3),
        )
        ref = modes[0]
        max_w_diff = max(
            (abs(a - b) for m in modes[1:] for a, b in zip(m.updated_weights, ref.updated_weights)), default=0.0
        )
        max_c_diff = max((abs(m.batch_cure_eq - ref.batch_cure_eq) for m in modes[1:]), default=0.0)
        digests_match = all(m.reduction_digest == ref.reduction_digest for m in modes[1:])
        return FiveWayParityReport(
            batch_id="five-way-parity",
            passed=digests_match and max_w_diff <= tolerance and max_c_diff <= tolerance,
            max_weight_diff=max_w_diff, max_cure_diff=max_c_diff, modes=modes,
        )

    def _run_bench_pass(self, items: int, batch_size: int) -> tuple[float, list[float]]:
        base_ts = 1_700_000_000_000
        samples = self.generate_synthetic_samples(items, seed=99, base_ts_ms=base_ts)
        win_cfg = CycleWindowConfig(base_ts, base_ts + items * 60 + 1000, micro_batch_size=batch_size, pad_to_multiple=True)
        policy = PolicySnapshot(policy_version="vulcan-2026.1", revision=1)
        ckpt = CheckpointState("ckpt-0000", "vulcan-2026.1", 1, 0, (0.15, 0.10, 0.08), 0.0, 0.0)
        ingestor = PressCycleIngestor(win_cfg)
        chunk_times: list[float] = []
        t0 = time.perf_counter()
        for start in range(0, len(samples), batch_size):
            c_t0 = time.perf_counter()
            plan = ingestor.ingest_batch(f"bench-{start}", "press-bench", policy.policy_version, samples[start : start + batch_size])
            red = self._reducer.reduce_batch(self._masker.apply_mask(plan, policy), policy)
            self._accumulator.accumulate_and_step(red, ckpt, policy, micro_chunk_size=batch_size)
            chunk_times.append((time.perf_counter() - c_t0) * 1000.0)
        return (time.perf_counter() - t0) * 1000.0, chunk_times

    def run_linear_benchmark(self, items: int = 1500, batch_size: int = 50) -> BenchmarkReport:
        """Measure throughput, P95 chunk latency, linear scaling ratio, and peak memory."""
        half_items = max(batch_size, items // 2)
        half_ms, _ = self._run_bench_pass(half_items, batch_size)
        full_ms, chunk_times = self._run_bench_pass(items, batch_size)

        already_tracing = tracemalloc.is_tracing()
        if not already_tracing:
            tracemalloc.start()
        else:
            tracemalloc.reset_peak()
        self._run_bench_pass(items, batch_size)
        _, peak_bytes = tracemalloc.get_traced_memory()
        if not already_tracing:
            tracemalloc.stop()

        ordered = sorted(chunk_times)
        p95_ms = ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))] if ordered else 0.0
        throughput = (items / (full_ms / 1000.0)) if full_ms > 0 else 0.0
        linear_ratio = (full_ms / half_ms) if half_ms > 0 else 1.0

        parity = self.verify_five_way_parity(
            self.generate_synthetic_samples(min(items, 120), seed=7),
            CycleWindowConfig(1_700_000_000_000, 1_700_000_100_000, micro_batch_size=8, pad_to_multiple=True),
            PolicySnapshot(policy_version="vulcan-2026.1", revision=1),
            CheckpointState("ckpt-0000", "vulcan-2026.1", 1, 0, (0.15, 0.10, 0.08), 0.0, 0.0),
        )
        return BenchmarkReport(
            items=items, batch_size=batch_size, elapsed_ms=round(full_ms, 3),
            throughput_items_per_s=round(throughput, 2), p95_chunk_ms=round(p95_ms, 3),
            peak_memory_kib=round(peak_bytes / 1024.0, 2), linear_ratio=round(linear_ratio, 3), parity_ok=parity.passed,
        )

    def run_fault_replay(self) -> list[FaultReplayCase]:
        """Execute deterministic fault-replay scenarios covering numerical and ledger guards."""
        cases: list[FaultReplayCase] = []
        base_ts = 1_700_000_000_000
        policy = PolicySnapshot(policy_version="vulcan-2026.1", revision=1)
        ckpt = CheckpointState("ckpt-0000", "vulcan-2026.1", 1, 0, (0.15, 0.10, 0.08), 0.0, 0.0)
        samples = self.generate_synthetic_samples(40, seed=11, base_ts_ms=base_ts)
        win_cfg = CycleWindowConfig(base_ts, base_ts + 50000, micro_batch_size=6, pad_to_multiple=True)

        parity = self.verify_five_way_parity(samples, win_cfg, policy, ckpt)
        cases.append(FaultReplayCase("five_way_parity", parity.passed, f"max_weight_diff={parity.max_weight_diff:.2e}"))

        exact = self._reducer.exact_sum([1_000_000_000.0, 1e-4, -1_000_000_000.0, 2e-4])
        cases.append(FaultReplayCase("baseline_cancellation", abs(exact - 3e-4) <= 1e-9, f"exact_sum={exact:.10f}"))

        dirty = [
            CuringProbeSample("d1", "cav-A", "steam", base_ts, 165.0, 2.0, 40.0, 0.9),
            CuringProbeSample("d2", "cav-A", "steam", base_ts + 10, -9999.0, 2.0, 40.0, 0.9),
            CuringProbeSample("d3", "cav-A", "steam", base_ts + 20, math.nan, 2.0, 40.0, 0.9),
            CuringProbeSample("d4", "cav-A", "steam", base_ts + 30, 165.0, 2.0, 40.0, 0.9, is_padding=True),
        ]
        masked_dirty = self._masker.apply_mask(PressCycleIngestor(win_cfg).ingest_batch("dirty", "p1", policy.policy_version, dirty), policy)
        mask_ok = masked_dirty.valid_count == 1 and masked_dirty.sentinel_count == 1 and masked_dirty.non_finite_count == 1
        cases.append(FaultReplayCase("sentinel_padding_floor", mask_ok, f"valid={masked_dirty.valid_count}, std={masked_dirty.moments.std_temp_c:.1e}"))

        ledger = VulcanLedgerStore(":memory:")
        coord = CureAuditCoordinator(ledger)
        try:
            coord.publish_policy(PolicySnapshot(policy_version="vulcan-2026.2", revision=1))
            coord.process_and_commit(batch_id="b-v2", press_id="p1", samples=samples[:12], window_start_ms=base_ts, window_end_ms=base_ts + 50000)
            rb = coord.rollback_policy("vulcan-2026.1")
            stale_blocked = False
            try:
                coord.process_and_commit(batch_id="b-v2-stale", press_id="p1", samples=samples[:8], window_start_ms=base_ts, window_end_ms=base_ts + 50000, policy_version="vulcan-2026.2")
            except FrozenPolicyError:
                stale_blocked = True
            cases.append(FaultReplayCase("rollback_freeze_guard", stale_blocked and "b-v2" in rb["frozen_batches"], f"frozen={rb['frozen_batches']}"))
        finally:
            ledger.close()
        return cases
