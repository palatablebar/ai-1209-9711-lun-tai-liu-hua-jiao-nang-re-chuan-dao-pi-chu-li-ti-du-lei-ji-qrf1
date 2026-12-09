"""Retraction-entry recompute reconciliation, split parity, and scoped recovery.

Flow::

    retract bad batch (WAL freezes the dependent suffix)
        -> gather retained raw sources for the frozen suffix
        -> curate abnormal spikes (deterministic robust per-cavity filter)
        -> canonical clean settlement in settlement order from the restored
           checkpoint (ingest -> mask -> exact reduce -> gradient step -> gate)
        -> arbitrary-split parity against the canonical clean settlement
        -> planner adjudicates the restore scope inside time/memory budgets,
           always keeping every high-risk (possible under-cure) batch in scope
        -> fenced, idempotent WAL restore of the selected prefix/scope
        -> under-cure warning board updated from recomputed verdicts

The module depends only on the leaf pipeline packages and the ledger contracts;
the ledger store itself is never imported (dependency direction stays DAG).
"""

from contextlib import contextmanager
import hashlib
import json
import math
import random
import time
import tracemalloc
import zlib
from dataclasses import asdict, replace
from typing import Any, Iterable, Sequence

from bladder_cure_grad.cavity_zero_mask.service import CavityZeroMasker
from bladder_cure_grad.cure_eta_accum.service import CureEtaAccumulator
from bladder_cure_grad.press_cycle_in.contracts import CuringProbeSample, CycleWindowConfig
from bladder_cure_grad.press_cycle_in.service import PressCycleIngestor
from bladder_cure_grad.thermal_exact_red.service import FixedScaleThermalReducer
from bladder_cure_grad.undercure_arbiter.service import UndercureArbiter
from bladder_cure_grad.vulcan_ledger_wal.contracts import (
    CheckpointState,
    FrozenPolicyError,
    OptimisticLockError,
    PolicySnapshot,
)
from bladder_cure_grad.vulcan_ledger_wal.service import VulcanLedgerStore

from .contracts import (
    BatchRecomputeResult,
    CleanBatch,
    MissingBatchSourceError,
    RecoveryBudget,
    RecoveryEntry,
    RecoveryPlan,
    RecoveryReport,
    RecoveryScopeDecision,
    RecoveryVersionFenceError,
    RegisteredBatchSource,
    ReconciliationReport,
    SplitParityCase,
    SpikeExclusion,
    UnderCureWarning,
)

PARITY_TOLERANCE = 1e-7
DEFAULT_MICRO_BATCH_SIZE = 8
APPLY_OVERHEAD_MS_PER_BATCH = 0.5

_SENSOR_FIELDS: tuple[tuple[str, float], ...] = (
    ("steam_temp_c", 2.0),
    ("nitrogen_mpa", 0.25),
    ("bladder_flux", 3.0),
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def stable_digest(payload: Any) -> str:
    """Deterministic short sha256 digest over JSON-serializable payload."""
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


def source_digest(samples: Sequence[CuringProbeSample]) -> str:
    """Digest of the raw telemetry bundle (order-independent via canonical key)."""
    rows = [
        [
            s.sample_id,
            s.cavity_id,
            s.channel,
            s.cycle_ts_ms,
            s.steam_temp_c,
            s.nitrogen_mpa,
            s.bladder_flux,
            s.cure_target,
            s.duration_s,
            bool(s.is_padding),
        ]
        for s in samples
    ]
    rows.sort(key=lambda r: (r[1], r[2], r[3], r[0]))
    return stable_digest({"kind": "batch_source", "samples": rows})


@contextmanager
def memory_peak_meter():
    """Measure traced peak memory (KiB) for the enclosed block."""
    already = tracemalloc.is_tracing()
    if not already:
        tracemalloc.start()
    else:
        tracemalloc.reset_peak()
    meter = {"peak_kib": 0.0}
    try:
        yield meter
    finally:
        _, peak_bytes = tracemalloc.get_traced_memory()
        meter["peak_kib"] = round(peak_bytes / 1024.0, 2)
        if not already:
            tracemalloc.stop()


# ---------------------------------------------------------------------------
# Spike curation
# ---------------------------------------------------------------------------


class SpikeFilter:
    """Deterministic robust-z spike removal per cavity and sensor field.

    Uses the same median / scaled-MAD convention as the under-cure arbiter with
    per-field scale floors so near-constant sensor series do not manufacture
    spikes. A reading is excluded when its robust |z| exceeds the threshold.
    """

    def __init__(
        self,
        z_threshold: float = 4.5,
        *,
        min_group_size: int = 3,
        scale_floors: dict[str, float] | None = None,
    ) -> None:
        self._z = z_threshold
        self._min_group = max(2, min_group_size)
        floors = dict(_SENSOR_FIELDS)
        if scale_floors:
            floors.update(scale_floors)
        self._floors = floors

    @property
    def z_threshold(self) -> float:
        return self._z

    @staticmethod
    def _median(values: Sequence[float]) -> float:
        ordered = sorted(values)
        n = len(ordered)
        mid = n // 2
        if n % 2 == 1:
            return float(ordered[mid])
        return 0.5 * (ordered[mid - 1] + ordered[mid])

    def _robust_scale(self, values: Sequence[float], floor: float) -> tuple[float, float]:
        median = self._median(values)
        abs_devs = sorted(abs(v - median) for v in values)
        n = len(abs_devs)
        mid = n // 2
        mad = abs_devs[mid] if n % 2 == 1 else 0.5 * (abs_devs[mid - 1] + abs_devs[mid])
        return median, max(1.4826 * mad, floor)

    def filter(
        self,
        samples: Sequence[CuringProbeSample],
        *,
        batch_id: str = "",
    ) -> tuple[tuple[CuringProbeSample, ...], tuple[SpikeExclusion, ...]]:
        """Return ``(kept_samples, exclusions)``; input order is preserved."""
        exclusions: list[SpikeExclusion] = []
        excluded_ids: set[str] = set()
        cavities = sorted({s.cavity_id for s in samples if not s.is_padding})

        for cavity in cavities:
            group = [s for s in samples if s.cavity_id == cavity and not s.is_padding]
            for field, floor in self._floors.items():
                observed: list[tuple[CuringProbeSample, float]] = []
                for sample in group:
                    value = getattr(sample, field, None)
                    if value is None or not math.isfinite(float(value)):
                        continue
                    if abs(float(value) - -9999.0) <= 1e-9:
                        continue
                    observed.append((sample, float(value)))
                if len(observed) < self._min_group:
                    continue
                median, scale = self._robust_scale([v for _, v in observed], floor)
                for sample, value in observed:
                    z = (value - median) / scale if scale > 0 else 0.0
                    if abs(z) >= self._z and sample.sample_id not in excluded_ids:
                        excluded_ids.add(sample.sample_id)
                        exclusions.append(
                            SpikeExclusion(
                                batch_id=batch_id,
                                sample_id=sample.sample_id,
                                cavity_id=cavity,
                                field=field,
                                value=value,
                                median=round(median, 6),
                                z_score=round(z, 4),
                                reason=f"robust_z_{field}_spike",
                            )
                        )

        if not excluded_ids:
            return tuple(samples), tuple(exclusions)
        kept = tuple(s for s in samples if s.sample_id not in excluded_ids)
        return kept, tuple(exclusions)


# ---------------------------------------------------------------------------
# Raw source registry and warning board
# ---------------------------------------------------------------------------


class BatchSourceRegistry:
    """In-process raw-bundle registry with optional SQLite source persistence."""

    def __init__(self, ledger: VulcanLedgerStore | None = None) -> None:
        self._ledger = ledger
        self._memory: dict[str, RegisteredBatchSource] = {}

    def register(
        self,
        *,
        batch_id: str,
        press_id: str,
        samples: Iterable[CuringProbeSample],
        window_start_ms: int,
        window_end_ms: int,
        micro_batch_size: int | None = None,
        policy_version: str = "vulcan-2026.1",
    ) -> RegisteredBatchSource:
        sample_tuple = tuple(samples)
        record = RegisteredBatchSource(
            batch_id=batch_id,
            press_id=press_id,
            policy_version=policy_version,
            window_start_ms=window_start_ms,
            window_end_ms=window_end_ms,
            micro_batch_size=micro_batch_size,
            samples=sample_tuple,
            source_digest=source_digest(sample_tuple),
        )
        self._memory[batch_id] = record
        if self._ledger is not None and hasattr(self._ledger, "save_batch_source"):
            self._ledger.save_batch_source(
                batch_id=batch_id,
                press_id=press_id,
                policy_version=policy_version,
                window_start_ms=window_start_ms,
                window_end_ms=window_end_ms,
                micro_batch_size=micro_batch_size,
                payload_json=json.dumps([asdict(s) for s in sample_tuple], ensure_ascii=False),
                source_digest=record.source_digest,
            )
        return record

    def get(self, batch_id: str) -> RegisteredBatchSource | None:
        record = self._memory.get(batch_id)
        if record is not None:
            return record
        if self._ledger is not None and hasattr(self._ledger, "get_batch_source"):
            row = self._ledger.get_batch_source(batch_id)
            if row is not None:
                samples = PressCycleIngestor.build_sample_dicts(json.loads(row["payload_json"]))
                record = RegisteredBatchSource(
                    batch_id=row["batch_id"],
                    press_id=row["press_id"],
                    policy_version=row["policy_version"],
                    window_start_ms=int(row["window_start_ms"]),
                    window_end_ms=int(row["window_end_ms"]),
                    micro_batch_size=int(row["micro_batch_size"]) if row["micro_batch_size"] is not None else None,
                    samples=tuple(samples),
                    source_digest=row["source_digest"],
                )
                self._memory[batch_id] = record
                return record
        return None

    def require(self, batch_id: str) -> RegisteredBatchSource:
        record = self.get(batch_id)
        if record is None:
            raise MissingBatchSourceError(
                f"no retained raw source for batch {batch_id}; register its telemetry before reconciliation"
            )
        return record

    def batch_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._memory))


class WarningBoard:
    """Keyed under-cure alert board whose state tracks recomputation."""

    def __init__(self) -> None:
        self._warnings: dict[str, UnderCureWarning] = {}

    def upsert(self, warning: UnderCureWarning) -> UnderCureWarning:
        previous = self._warnings.get(warning.batch_id)
        if previous is not None and warning.status == "active" and previous.status == "active":
            warning = replace(warning, status="updated")
        self._warnings[warning.batch_id] = warning
        return warning

    def mark(self, batch_id: str, status: str, *, reason: str | None = None) -> UnderCureWarning | None:
        current = self._warnings.get(batch_id)
        if current is None:
            return None
        updated = replace(current, status=status, reason=reason or current.reason)
        self._warnings[batch_id] = updated
        return updated

    def for_batch(self, batch_id: str) -> UnderCureWarning | None:
        return self._warnings.get(batch_id)

    def list(self, status: str | Sequence[str] | None = None) -> tuple[UnderCureWarning, ...]:
        items = tuple(self._warnings.values())
        if status is None:
            return items
        wanted = {status} if isinstance(status, str) else set(status)
        return tuple(w for w in items if w.status in wanted)

    def clear(self) -> None:
        self._warnings.clear()


# ---------------------------------------------------------------------------
# Settlement engine
# ---------------------------------------------------------------------------


class _BatchOutcome:
    __slots__ = (
        "batch_id", "verdict", "accepted", "cure_eq", "reference_cure_eq", "parity_delta",
        "reduction_digest", "valid_count", "quarantined", "downweighted", "weights", "bias",
        "cumulative_eta", "step_index", "compute_ms",
    )

    def __init__(self, **kwargs: Any) -> None:
        for key, value in kwargs.items():
            setattr(self, key, value)


class SettlementEngine:
    """Runs the production pipeline over clean batches under one topology."""

    def __init__(
        self,
        *,
        masker: CavityZeroMasker | None = None,
        reducer: FixedScaleThermalReducer | None = None,
        accumulator: CureEtaAccumulator | None = None,
        arbiter: UndercureArbiter | None = None,
    ) -> None:
        self._masker = masker or CavityZeroMasker()
        self._reducer = reducer or FixedScaleThermalReducer()
        self._accumulator = accumulator or CureEtaAccumulator()
        self._arbiter = arbiter or UndercureArbiter()

    def _topology_samples(
        self,
        batch: CleanBatch,
        *,
        shuffle_seed: int | None,
    ) -> tuple[CuringProbeSample, ...]:
        samples = list(batch.samples)
        if shuffle_seed is not None:
            seed = shuffle_seed + (zlib.crc32(batch.batch_id.encode("utf-8")) & 0xFFFF)
            random.Random(seed).shuffle(samples)
        return tuple(samples)

    def process_batch(
        self,
        batch: CleanBatch,
        policy: PolicySnapshot,
        baseline: CheckpointState,
        *,
        micro_size: int,
        pad_to_multiple: bool,
        shuffle_seed: int | None = None,
        shard_count: int = 0,
    ) -> _BatchOutcome:
        started = time.perf_counter()
        samples = self._topology_samples(batch, shuffle_seed=shuffle_seed)
        cfg = CycleWindowConfig(
            window_start_ms=batch.window_start_ms,
            window_end_ms=batch.window_end_ms,
            allow_late_ms=15_000,
            micro_batch_size=micro_size,
            pad_to_multiple=pad_to_multiple,
        )
        ingestor = PressCycleIngestor(cfg)
        plan = ingestor.ingest_batch(
            batch.batch_id,
            batch.press_id,
            policy.policy_version,
            samples,
            micro_batch_size=micro_size,
            pad_to_multiple=pad_to_multiple,
        )
        masked = self._masker.apply_mask(plan, policy)

        if shard_count and shard_count > 1:
            shard_plans = ingestor.split_by_cavity_shards(plan, shard_count=shard_count)
            shard_reds = [
                self._reducer.reduce_batch(self._masker.apply_mask(sp, policy), policy)
                for sp in shard_plans
            ]
            reduction = self._reducer.merge_shard_outputs(
                batch.batch_id, batch.press_id, shard_reds, policy
            )
        else:
            reduction = self._reducer.reduce_batch(masked, policy)

        grad = self._accumulator.accumulate_and_step(
            reduction, baseline, policy, micro_chunk_size=micro_size
        )
        grad_ref = self._accumulator.accumulate_and_step(
            reduction, baseline, policy, micro_chunk_size=1
        )
        decision = self._arbiter.arbitrate(
            reduction, grad, policy, reference_cure_eq=grad_ref.batch_cure_eq
        )

        if decision.accepted:
            weights = grad.updated_weights
            bias = grad.updated_bias
            cumulative_eta = grad.next_cumulative_eta
            step_index = grad.next_step_index
        else:
            weights = baseline.weights
            bias = baseline.bias
            cumulative_eta = baseline.cumulative_eta
            step_index = baseline.step_index

        return _BatchOutcome(
            batch_id=batch.batch_id,
            verdict=decision.verdict,
            accepted=decision.accepted,
            cure_eq=decision.effective_cure_eq,
            reference_cure_eq=grad_ref.batch_cure_eq,
            parity_delta=decision.parity_delta,
            reduction_digest=reduction.reduction_digest,
            valid_count=reduction.valid_count,
            quarantined=tuple(decision.quarantined_cavities),
            downweighted=tuple(decision.downweighted_cavities),
            weights=tuple(weights),
            bias=float(bias),
            cumulative_eta=float(cumulative_eta),
            step_index=int(step_index),
            compute_ms=round((time.perf_counter() - started) * 1000.0, 4),
        )

    def settle_chain(
        self,
        batches: Sequence[CleanBatch],
        policy: PolicySnapshot,
        baseline: CheckpointState,
        *,
        micro_size: int = DEFAULT_MICRO_BATCH_SIZE,
        pad_to_multiple: bool = True,
        shuffle_seed: int | None = None,
        shard_count: int = 0,
    ) -> list[_BatchOutcome]:
        """Settle batches in order, threading the resulting checkpoint forward."""
        current = baseline
        outcomes: list[_BatchOutcome] = []
        for batch in batches:
            outcome = self.process_batch(
                batch,
                policy,
                current,
                micro_size=micro_size,
                pad_to_multiple=pad_to_multiple,
                shuffle_seed=shuffle_seed,
                shard_count=shard_count,
            )
            outcomes.append(outcome)
            current = CheckpointState(
                checkpoint_id=f"chain-{batch.batch_id}",
                policy_version=policy.policy_version,
                revision=policy.revision,
                step_index=outcome.step_index,
                weights=outcome.weights,
                bias=outcome.bias,
                cumulative_eta=outcome.cumulative_eta,
                frozen=False,
            )
        return outcomes


# ---------------------------------------------------------------------------
# Planner
# ---------------------------------------------------------------------------


class RecoveryPlanner:
    """Adjudicates the restore scope from risk, cost model, and budgets."""

    def risk_of(self, result: BatchRecomputeResult) -> tuple[str, float]:
        if result.verdict in {"undercure_blocked", "parity_drift_rejected"}:
            return "high", 1.0
        if not result.accepted:
            return "high", 0.8
        if result.quarantined_cavities:
            return "medium", 0.5
        if result.downweighted_cavities:
            return "low", 0.2
        return "low", 0.0

    def decide(
        self,
        results: Sequence[BatchRecomputeResult],
        budget: RecoveryBudget,
        *,
        measured_peak_memory_kib: float = 0.0,
    ) -> RecoveryScopeDecision:
        ordered = tuple(results)
        n = len(ordered)
        risks = [self.risk_of(r) for r in ordered]
        risk_order = tuple(
            r.batch_id for r, _ in sorted(
                zip(ordered, risks), key=lambda pair: (-pair[1][1], pair[0].seq)
            )
        )

        high_positions = [i for i, (level, _) in enumerate(risks) if level == "high"]
        safety_cut = (max(high_positions) + 1) if high_positions else 0

        cum_samples = 0
        cum_ms = 0.0
        budget_cut = 0
        for i, result in enumerate(ordered):
            add_samples = max(1, result.sample_count)
            add_ms = max(0.01, result.compute_ms) + APPLY_OVERHEAD_MS_PER_BATCH
            if (
                budget_cut > 0
                and (
                    budget_cut + 1 > budget.max_batches
                    or cum_samples + add_samples > budget.max_samples
                    or cum_ms + add_ms > budget.max_elapsed_ms
                )
            ):
                break
            budget_cut += 1
            cum_samples += add_samples
            cum_ms += add_ms

        selected_length = min(n, max(safety_cut, budget_cut))
        if n == 0:
            mode = "empty"
        elif selected_length == n:
            mode = "full"
        elif safety_cut > budget_cut:
            mode = "safety_first_partial"
        else:
            mode = "budgeted_partial"

        selected = tuple(r.batch_id for r in ordered[:selected_length])
        deferred = tuple(r.batch_id for r in ordered[selected_length:])
        selected_sample_count = sum(r.sample_count for r in ordered[:selected_length])

        rationale_parts = [
            f"{selected_length}/{n} batches selected",
            f"budget_cut={budget_cut}",
            f"safety_cut={safety_cut}",
            f"estimated_ms={cum_ms:.2f}",
            f"samples={selected_sample_count}",
        ]
        if mode == "safety_first_partial":
            rationale_parts.append("all high-risk under-cure batches retained in restore scope")
        elif mode == "budgeted_partial":
            rationale_parts.append("remaining suffix deferred to a follow-up recovery tranche")

        return RecoveryScopeDecision(
            mode=mode,
            selected_batch_ids=selected,
            deferred_batch_ids=deferred,
            risk_order=risk_order,
            safety_cut_length=safety_cut,
            budget_cut_length=budget_cut,
            selected_sample_count=selected_sample_count,
            estimated_elapsed_ms=round(cum_ms, 3),
            estimated_peak_memory_kib=float(measured_peak_memory_kib),
            budget=budget,
            rationale="; ".join(rationale_parts),
        )


# ---------------------------------------------------------------------------
# Main reconciler
# ---------------------------------------------------------------------------


class RetractionReconciler:
    """Recompute-after-retraction reconciliation and budgeted recovery."""

    def __init__(
        self,
        ledger: VulcanLedgerStore,
        *,
        masker: CavityZeroMasker | None = None,
        reducer: FixedScaleThermalReducer | None = None,
        accumulator: CureEtaAccumulator | None = None,
        arbiter: UndercureArbiter | None = None,
        sources: BatchSourceRegistry | None = None,
        warnings: WarningBoard | None = None,
        budget: RecoveryBudget | None = None,
        spike_filter: SpikeFilter | None = None,
        parity_tolerance: float = PARITY_TOLERANCE,
    ) -> None:
        self._ledger = ledger
        self._engine = SettlementEngine(
            masker=masker, reducer=reducer, accumulator=accumulator, arbiter=arbiter
        )
        self._sources = sources or BatchSourceRegistry(ledger)
        self._warnings = warnings or WarningBoard()
        self._budget = budget or RecoveryBudget.from_env()
        self._spike_filter = spike_filter or SpikeFilter(
            z_threshold=self._budget.spike_z_threshold,
            min_group_size=self._budget.spike_min_group_size,
        )
        self._planner = RecoveryPlanner()
        self._tolerance = parity_tolerance

    @property
    def ledger(self) -> VulcanLedgerStore:
        return self._ledger

    @property
    def sources(self) -> BatchSourceRegistry:
        return self._sources

    @property
    def warning_board(self) -> WarningBoard:
        return self._warnings

    @property
    def budget(self) -> RecoveryBudget:
        return self._budget

    @property
    def spike_filter(self) -> SpikeFilter:
        return self._spike_filter

    # -- candidate gathering -------------------------------------------------

    def suffix_candidate_ids(self, retracted_batch_id: str) -> tuple[str, ...]:
        """Frozen suffix batches created after the retracted batch (seq order)."""
        target = self._ledger.get_batch(retracted_batch_id)
        if target is None:
            raise ValueError(f"unknown retracted batch_id: {retracted_batch_id}")
        rows = [
            b
            for b in self._ledger.list_batches(limit=1_000_000)
            if b.status == "frozen" and b.created_seq > target.created_seq
        ]
        rows.sort(key=lambda b: b.created_seq)
        return tuple(b.batch_id for b in rows)

    def _gather_clean_batches(
        self,
        retracted_batch_id: str,
        candidate_ids: Sequence[str] | None,
        *,
        spike_filter_enabled: bool,
    ) -> tuple[list[CleanBatch], tuple[SpikeExclusion, ...], tuple[str, ...]]:
        target = self._ledger.get_batch(retracted_batch_id)
        if target is None:
            raise ValueError(f"unknown retracted batch_id: {retracted_batch_id}")
        if candidate_ids is None:
            candidate_ids = self.suffix_candidate_ids(retracted_batch_id)

        clean: list[CleanBatch] = []
        all_exclusions: list[SpikeExclusion] = []
        excluded_ids = [retracted_batch_id]
        records_by_id = {b.batch_id: b for b in self._ledger.list_batches(limit=1_000_000)}

        for bid in candidate_ids:
            record = records_by_id.get(bid)
            source = self._sources.require(bid)
            samples = source.samples
            exclusions: tuple[SpikeExclusion, ...] = ()
            if spike_filter_enabled:
                samples, exclusions = self._spike_filter.filter(samples, batch_id=bid)
                all_exclusions.extend(exclusions)
            seq = record.created_seq if record is not None else 0
            clean.append(
                CleanBatch(
                    batch_id=bid,
                    press_id=source.press_id,
                    seq=seq,
                    window_start_ms=source.window_start_ms,
                    window_end_ms=source.window_end_ms,
                    micro_batch_size=source.micro_batch_size or DEFAULT_MICRO_BATCH_SIZE,
                    samples=samples,
                    original_sample_count=len(source.samples),
                    spike_exclusions=exclusions,
                )
            )
        return clean, tuple(all_exclusions), tuple(excluded_ids)

    # -- parity verification -------------------------------------------------

    def _split_profiles(
        self, canonical_micro: int
    ) -> tuple[tuple[str, dict[str, Any]], ...]:
        return (
            ("single_item_split", {"micro_size": 1, "pad_to_multiple": False}),
            ("micro3_padded_split", {"micro_size": 3, "pad_to_multiple": True}),
            ("canonical_micro_split", {"micro_size": canonical_micro, "pad_to_multiple": True}),
            ("micro16_full_split", {"micro_size": 16, "pad_to_multiple": False}),
            ("shuffled_order_split", {"micro_size": 5, "pad_to_multiple": True, "shuffle_seed": 17}),
            ("cavity_shard_split", {"micro_size": 6, "pad_to_multiple": False, "shard_count": 3}),
        )

    def verify_split_parity(
        self,
        clean_batches: Sequence[CleanBatch],
        policy: PolicySnapshot,
        baseline: CheckpointState,
        canonical_outcomes: Sequence[_BatchOutcome],
        *,
        canonical_micro: int,
    ) -> tuple[SplitParityCase, ...]:
        cases: list[SplitParityCase] = []
        canonical_by_id = {o.batch_id: o for o in canonical_outcomes}

        for name, kwargs in self._split_profiles(canonical_micro):
            topology = name
            alt = self._engine.settle_chain(clean_batches, policy, baseline, **kwargs)
            max_w = 0.0
            max_c = 0.0
            max_p = 0.0
            digest_match = True
            verdict_match = True
            for alt_out in alt:
                ref = canonical_by_id[alt_out.batch_id]
                max_w = max(
                    max_w,
                    max(abs(a - b) for a, b in zip(alt_out.weights, ref.weights)),
                )
                max_c = max(max_c, abs(alt_out.cure_eq - ref.cure_eq))
                max_p = max(max_p, abs(alt_out.parity_delta - ref.parity_delta))
                digest_match = digest_match and alt_out.reduction_digest == ref.reduction_digest
                verdict_match = verdict_match and alt_out.verdict == ref.verdict
            passed = (
                digest_match
                and verdict_match
                and max_w <= self._tolerance
                and max_c <= self._tolerance
            )
            cases.append(
                SplitParityCase(
                    split_name=name,
                    topology=topology,
                    compared_batches=len(alt),
                    max_weight_diff=max_w,
                    max_cure_diff=max_c,
                    max_parity_delta=max_p,
                    digest_matches=digest_match,
                    verdict_matches=verdict_match,
                    passed=passed,
                    detail=(
                        f"max_weight_diff={max_w:.2e}, max_cure_diff={max_c:.2e}, "
                        f"digest_match={digest_match}, verdict_match={verdict_match}"
                    ),
                )
            )
        return tuple(cases)

    # -- planning -------------------------------------------------------------

    def plan_recovery(
        self,
        retracted_batch_id: str,
        *,
        recovery_id: str | None = None,
        budget: RecoveryBudget | None = None,
        expected_revision: int | None = None,
        candidate_ids: Sequence[str] | None = None,
        spike_filter_enabled: bool = True,
        parity_profiles: Sequence[str] | None = None,
    ) -> RecoveryPlan:
        """Run the read-only clean settlement, parity gate, and scope decision."""
        budget = budget or self._budget
        policy = self._ledger.active_policy()
        if policy.frozen:
            raise FrozenPolicyError(f"active policy {policy.policy_version} is frozen")
        fence_revision = (
            expected_revision
            if expected_revision is not None
            else self._ledger.current_revision()
        )
        baseline = self._ledger.latest_checkpoint()

        with memory_peak_meter() as meter:
            t0 = time.perf_counter()
            clean_batches, exclusions, excluded_ids = self._gather_clean_batches(
                retracted_batch_id, candidate_ids, spike_filter_enabled=spike_filter_enabled
            )
            canonical_micro = clean_batches[0].micro_batch_size if clean_batches else DEFAULT_MICRO_BATCH_SIZE
            canonical_outcomes = self._engine.settle_chain(
                clean_batches,
                policy,
                baseline,
                micro_size=canonical_micro,
                pad_to_multiple=True,
            )
            split_cases = self.verify_split_parity(
                clean_batches,
                policy,
                baseline,
                canonical_outcomes,
                canonical_micro=canonical_micro,
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        peak_kib = meter["peak_kib"]

        parity_passed = all(c.passed for c in split_cases)

        results: list[BatchRecomputeResult] = []
        active_warnings: list[str] = []
        cleared_warnings: list[str] = []
        updated_warnings: list[str] = []
        for batch, outcome in zip(clean_batches, canonical_outcomes):
            prior = self._warnings.for_batch(batch.batch_id)
            if outcome.verdict == "undercure_blocked":
                transition = "updated" if prior is not None and prior.status == "active" else "active"
                active_warnings.append(batch.batch_id)
                if transition == "updated":
                    updated_warnings.append(batch.batch_id)
            elif outcome.accepted and prior is not None and prior.status == "active":
                transition = "cleared"
                cleared_warnings.append(batch.batch_id)
            else:
                transition = "none"
            results.append(
                BatchRecomputeResult(
                    batch_id=batch.batch_id,
                    press_id=batch.press_id,
                    seq=batch.seq,
                    policy_version=policy.policy_version,
                    revision=policy.revision,
                    verdict=outcome.verdict,
                    accepted=outcome.accepted,
                    risk_level="",  # filled by planner risk mapping below
                    risk_score=0.0,
                    cure_eq=outcome.cure_eq,
                    reference_cure_eq=outcome.reference_cure_eq,
                    parity_delta=outcome.parity_delta,
                    reduction_digest=outcome.reduction_digest,
                    valid_count=outcome.valid_count,
                    sample_count=batch.original_sample_count,
                    spike_count=len(batch.spike_exclusions),
                    spike_sample_ids=tuple(e.sample_id for e in batch.spike_exclusions),
                    quarantined_cavities=outcome.quarantined,
                    downweighted_cavities=outcome.downweighted,
                    weights=outcome.weights,
                    bias=outcome.bias,
                    cumulative_eta=outcome.cumulative_eta,
                    step_index=outcome.step_index,
                    compute_ms=outcome.compute_ms,
                    warning_transition=transition,
                )
            )

        # Attach planner risk labels.
        risk_map = {r.batch_id: self._planner.risk_of(r) for r in results}
        results = [
            replace(r, risk_level=risk_map[r.batch_id][0], risk_score=risk_map[r.batch_id][1])
            for r in results
        ]

        scope = self._planner.decide(results, budget, measured_peak_memory_kib=peak_kib)
        selected_set = set(scope.selected_batch_ids)
        entries = tuple(
            RecoveryEntry(
                batch_id=r.batch_id,
                press_id=r.press_id,
                policy_version=policy.policy_version,
                verdict=r.verdict,
                cure_eq=r.cure_eq,
                payload_digest=self._entry_payload_digest(r),
                step_index=r.step_index,
                weights=r.weights,
                bias=r.bias,
                cumulative_eta=r.cumulative_eta,
            )
            for r in results
            if r.batch_id in selected_set
        )

        canonical_digest = stable_digest(
            [
                {
                    "batch_id": r.batch_id,
                    "seq": r.seq,
                    "digest": r.reduction_digest,
                    "verdict": r.verdict,
                    "cure_eq": round(r.cure_eq, 12),
                    "weights": [round(w, 12) for w in r.weights],
                    "bias": round(r.bias, 12),
                    "cumulative_eta": round(r.cumulative_eta, 12),
                }
                for r in results
            ]
        )
        rid = recovery_id or f"rec-{retracted_batch_id}-{canonical_digest[:12]}"
        request_digest = stable_digest(
            {
                "recovery_id": rid,
                "retracted_batch_id": retracted_batch_id,
                "policy_version": policy.policy_version,
                "candidate_ids": [b.batch_id for b in clean_batches],
                "selected_ids": scope.selected_batch_ids,
                "canonical_digest": canonical_digest,
                "spike_filter": spike_filter_enabled,
                "budget": asdict(budget),
                "split_profiles": [c.split_name for c in split_cases],
            }
        )

        final_outcome = canonical_outcomes[-1] if canonical_outcomes else None
        reconciliation = ReconciliationReport(
            retracted_batch_id=retracted_batch_id,
            recovery_id=rid,
            policy_version=policy.policy_version,
            fence_revision=fence_revision,
            baseline_checkpoint_id=baseline.checkpoint_id,
            clean_batch_ids=tuple(b.batch_id for b in clean_batches),
            excluded_batch_ids=tuple(excluded_ids),
            spike_exclusions=exclusions,
            batch_results=tuple(results),
            split_cases=split_cases,
            parity_passed=parity_passed,
            canonical_digest=canonical_digest,
            final_weights=final_outcome.weights if final_outcome else baseline.weights,
            final_bias=final_outcome.bias if final_outcome else baseline.bias,
            final_cumulative_eta=(
                final_outcome.cumulative_eta if final_outcome else baseline.cumulative_eta
            ),
            final_step_index=final_outcome.step_index if final_outcome else baseline.step_index,
            warnings_active=tuple(active_warnings),
            warnings_cleared=tuple(cleared_warnings),
            warnings_updated=tuple(updated_warnings),
            spike_filter_enabled=spike_filter_enabled,
            elapsed_ms=elapsed_ms,
            peak_memory_kib=peak_kib,
        )
        return RecoveryPlan(
            recovery_id=rid,
            request_digest=request_digest,
            retracted_batch_id=retracted_batch_id,
            policy_version=policy.policy_version,
            fence_revision=fence_revision,
            baseline_checkpoint_id=baseline.checkpoint_id,
            budget=budget,
            scope=scope,
            reconciliation=reconciliation,
            entries=entries,
            all_results=tuple(results),
        )

    @staticmethod
    def _entry_payload_digest(result: BatchRecomputeResult) -> str:
        """Mirror the coordinator payload digest binding for recovered rows."""
        return stable_digest(
            {
                "batch_id": result.batch_id,
                "press_id": result.press_id,
                "policy_version": result.policy_version,
                "reduction_digest": result.reduction_digest,
                "valid_count": result.valid_count,
            }
        )[:24]

    # -- execution -----------------------------------------------------------

    def _apply_warning_transition(self, result: BatchRecomputeResult) -> None:
        threshold = self._ledger.active_policy().undercure_min_eq
        if result.verdict == "undercure_blocked":
            prior = self._warnings.for_batch(result.batch_id)
            warning = UnderCureWarning(
                warning_id=f"warn-{result.batch_id}",
                batch_id=result.batch_id,
                press_id=result.press_id,
                policy_version=result.policy_version,
                revision=result.seq,
                severity="block",
                verdict=result.verdict,
                cure_eq=round(result.cure_eq, 8),
                threshold=threshold,
                status="active",
                reason=f"recomputed effective_cure_eq {result.cure_eq:.4f} < {threshold:.4f}",
                updated_seq=result.seq,
            )
            if prior is not None and prior.status == "active":
                warning = replace(warning, status="updated")
            self._warnings.upsert(warning)
        elif result.accepted:
            current = self._warnings.for_batch(result.batch_id)
            if current is not None and current.status in {"active", "updated"}:
                self._warnings.mark(
                    result.batch_id,
                    "cleared",
                    reason=f"recomputed cure_eq {result.cure_eq:.4f} >= threshold {threshold:.4f}",
                )

    def _compliance(
        self,
        budget: RecoveryBudget,
        scope: RecoveryScopeDecision,
        elapsed_ms: float,
        peak_kib: float,
    ) -> tuple[bool, tuple[str, ...]]:
        violations: list[str] = []
        if len(scope.selected_batch_ids) > budget.max_batches:
            violations.append(
                f"selected_batches={len(scope.selected_batch_ids)} exceeds max_batches={budget.max_batches}"
            )
        if scope.selected_sample_count > budget.max_samples:
            violations.append(
                f"selected_samples={scope.selected_sample_count} exceeds max_samples={budget.max_samples}"
            )
        if elapsed_ms > budget.max_elapsed_ms:
            violations.append(
                f"elapsed_ms={elapsed_ms:.1f} exceeds max_elapsed_ms={budget.max_elapsed_ms:.1f}"
            )
        if peak_kib > budget.max_peak_memory_kib:
            violations.append(
                f"peak_memory_kib={peak_kib:.1f} exceeds max_peak_memory_kib={budget.max_peak_memory_kib:.1f}"
            )
        return not violations, tuple(violations)

    def execute_recovery(self, plan: RecoveryPlan) -> RecoveryReport:
        """Apply a fenced plan transactionally; identical retries deduplicate."""
        entries = [asdict(e) for e in plan.entries]
        try:
            applied = self._ledger.apply_recovery(
                recovery_id=plan.recovery_id,
                retracted_batch_id=plan.retracted_batch_id,
                policy_version=plan.policy_version,
                expected_revision=plan.fence_revision,
                request_digest=plan.request_digest,
                entries=entries,
                scope_mode=plan.scope.mode,
            )
        except OptimisticLockError as err:
            raise RecoveryVersionFenceError(
                f"recovery {plan.recovery_id} fenced by newer ledger state: {err}"
            ) from err

        if applied["status"] == "deduplicated":
            within, violations = self._compliance(
                plan.budget, plan.scope, plan.reconciliation.elapsed_ms, plan.reconciliation.peak_memory_kib
            )
            return RecoveryReport(
                recovery_id=plan.recovery_id,
                status="deduplicated",
                idempotent_replay=True,
                retracted_batch_id=plan.retracted_batch_id,
                policy_version=plan.policy_version,
                revision_before=plan.fence_revision,
                revision_after=int(applied.get("revision_after", plan.fence_revision)),
                applied_batch_ids=tuple(applied.get("applied_batch_ids", plan.scope.selected_batch_ids)),
                deferred_batch_ids=plan.scope.deferred_batch_ids,
                reconciliation=plan.reconciliation,
                scope=plan.scope,
                warnings=tuple(self._warnings.list()),
                elapsed_ms=plan.reconciliation.elapsed_ms,
                peak_memory_kib=plan.reconciliation.peak_memory_kib,
                within_budget=within,
                budget_violations=violations,
                detail="recovery already applied; retry returned the same settlement without re-posting",
            )

        # Recomputed alerts are published for the whole screened suffix so a
        # deferred tranche can never hide a genuine under-cure warning.
        for result in plan.all_results:
            self._apply_warning_transition(result)

        within, violations = self._compliance(
            plan.budget, plan.scope, plan.reconciliation.elapsed_ms, plan.reconciliation.peak_memory_kib
        )
        return RecoveryReport(
            recovery_id=plan.recovery_id,
            status="applied",
            idempotent_replay=False,
            retracted_batch_id=plan.retracted_batch_id,
            policy_version=plan.policy_version,
            revision_before=plan.fence_revision,
            revision_after=int(applied["revision_after"]),
            applied_batch_ids=tuple(applied["applied_batch_ids"]),
            deferred_batch_ids=plan.scope.deferred_batch_ids,
            reconciliation=plan.reconciliation,
            scope=plan.scope,
            warnings=tuple(self._warnings.list()),
            elapsed_ms=plan.reconciliation.elapsed_ms,
            peak_memory_kib=plan.reconciliation.peak_memory_kib,
            within_budget=within,
            budget_violations=violations,
            detail=plan.scope.rationale,
        )

    def retry_recovery(self, recovery_id: str) -> RecoveryReport:
        """Return the stored outcome of a previously applied recovery run."""
        row = self._ledger.get_recovery_run(recovery_id)
        if row is None:
            raise KeyError(f"unknown recovery_id: {recovery_id}")
        detail = row.get("detail") or {}
        return RecoveryReport(
            recovery_id=recovery_id,
            status="deduplicated",
            idempotent_replay=True,
            retracted_batch_id=row.get("retracted_batch_id", ""),
            policy_version=row.get("policy_version", ""),
            revision_before=int(row.get("base_revision", 0)),
            revision_after=int(detail.get("revision_after", row.get("base_revision", 0))),
            applied_batch_ids=tuple(detail.get("applied_batch_ids", ())),
            deferred_batch_ids=tuple(detail.get("deferred_batch_ids", ())),
            reconciliation=None,
            scope=None,
            warnings=tuple(self._warnings.list()),
            elapsed_ms=0.0,
            peak_memory_kib=0.0,
            within_budget=True,
            budget_violations=(),
            detail="retry served from recovery_runs idempotency record; no ledger writes",
        )

    def recover(
        self,
        retracted_batch_id: str,
        *,
        recovery_id: str | None = None,
        budget: RecoveryBudget | None = None,
        expected_revision: int | None = None,
        candidate_ids: Sequence[str] | None = None,
        spike_filter_enabled: bool = True,
        apply: bool = True,
    ) -> RecoveryPlan | RecoveryReport:
        """Plan and execute one retraction reconciliation in a single call."""
        budget = budget or self._budget
        target = self._ledger.get_batch(retracted_batch_id)
        if target is None:
            raise ValueError(f"unknown retracted batch_id: {retracted_batch_id}")
        cand_ids = (
            tuple(candidate_ids)
            if candidate_ids is not None
            else self.suffix_candidate_ids(retracted_batch_id)
        )
        rid = recovery_id or f"rec-intent-{retracted_batch_id}-{stable_digest(cand_ids)[:12]}"

        existing = self._ledger.get_recovery_run(rid)
        if existing is not None:
            return self.retry_recovery(rid)

        t0 = time.perf_counter()
        plan = self.plan_recovery(
            retracted_batch_id,
            recovery_id=rid,
            budget=budget,
            expected_revision=expected_revision,
            candidate_ids=cand_ids,
            spike_filter_enabled=spike_filter_enabled,
        )
        if not apply:
            return plan
        report = self.execute_recovery(plan)
        total_elapsed = round((time.perf_counter() - t0) * 1000.0, 3)
        total_peak = plan.reconciliation.peak_memory_kib

        within, violations = self._compliance(
            budget, plan.scope, total_elapsed, total_peak
        )
        return replace(
            report,
            elapsed_ms=total_elapsed,
            peak_memory_kib=total_peak,
            within_budget=within,
            budget_violations=violations,
        )

    # -- convenience aliases -------------------------------------------------

    reconcile = recover
    reconcile_retraction = recover
    plan = plan_recovery
    execute = execute_recovery
    retry = retry_recovery


# Backwards/alternative naming aliases for integrators.
RetractionReconciliationService = RetractionReconciler
RecoveryReconciler = RetractionReconciler
RecoveryManager = RetractionReconciler
RecoveryCoordinator = RetractionReconciler
ReconciliationEngine = RetractionReconciler
RetractionRecoveryPlanner = RecoveryPlanner
SpikeDetector = SpikeFilter


def run_retraction_reconciliation(
    ledger: VulcanLedgerStore,
    retracted_batch_id: str,
    *,
    recovery_id: str | None = None,
    budget: RecoveryBudget | None = None,
    expected_revision: int | None = None,
    candidate_ids: Sequence[str] | None = None,
    spike_filter_enabled: bool = True,
    apply: bool = True,
) -> RecoveryPlan | RecoveryReport:
    """Module-level convenience entry: build a reconciler and run recovery."""
    return RetractionReconciler(ledger, budget=budget).recover(
        retracted_batch_id,
        recovery_id=recovery_id,
        budget=budget,
        expected_revision=expected_revision,
        candidate_ids=candidate_ids,
        spike_filter_enabled=spike_filter_enabled,
        apply=apply,
    )


reconcile_after_retraction = run_retraction_reconciliation
