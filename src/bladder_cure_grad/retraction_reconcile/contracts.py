"""Contracts for retraction-triggered recompute reconciliation and scoped recovery.

The recovery flow binds every recomputation to the active ``(policy_version,
revision)`` ledger fence, replays the surviving clean batches in settlement
order, verifies arbitrary splits against the canonical clean settlement, and
adjudicates how much of the frozen suffix can be restored inside the
production time/memory budgets.
"""

from dataclasses import dataclass, field

from bladder_cure_grad.press_cycle_in.contracts import CuringProbeSample
from bladder_cure_grad.vulcan_ledger_wal.contracts import OptimisticLockError


# ---------------------------------------------------------------------------
# Budget and spike curation
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RecoveryBudget:
    """Production limits for one recovery adjudication/execution.

    ``max_elapsed_ms`` and ``max_peak_memory_kib`` are the shift-handover
    time ceiling and the tracemalloc peak-memory ceiling inherited from the
    production benchmark envelope. ``max_batches``/``max_samples`` bound the
    scope the planner is allowed to restore in one tranche.
    """

    max_elapsed_ms: float = 30_000.0
    max_peak_memory_kib: float = 262_144.0  # 256 MiB
    max_batches: int = 10_000
    max_samples: int = 200_000
    spike_z_threshold: float = 4.5
    spike_min_group_size: int = 3

    @classmethod
    def from_env(cls) -> "RecoveryBudget":
        """Build a budget from ``BLADDER_RECOVERY_*`` environment overrides."""
        import os

        defaults = cls()

        def _float(name: str, default: float) -> float:
            raw = os.environ.get(name)
            return float(raw) if raw else default

        def _int(name: str, default: int) -> int:
            raw = os.environ.get(name)
            return int(raw) if raw else default

        return cls(
            max_elapsed_ms=_float("BLADDER_RECOVERY_MAX_ELAPSED_MS", defaults.max_elapsed_ms),
            max_peak_memory_kib=_float(
                "BLADDER_RECOVERY_MAX_PEAK_MEMORY_KIB", defaults.max_peak_memory_kib
            ),
            max_batches=_int("BLADDER_RECOVERY_MAX_BATCHES", defaults.max_batches),
            max_samples=_int("BLADDER_RECOVERY_MAX_SAMPLES", defaults.max_samples),
            spike_z_threshold=_float(
                "BLADDER_RECOVERY_SPIKE_Z_THRESHOLD", defaults.spike_z_threshold
            ),
        )


@dataclass(frozen=True, slots=True)
class SpikeExclusion:
    """A single abnormal spike reading removed before clean settlement."""

    batch_id: str
    sample_id: str
    cavity_id: str
    field: str
    value: float
    median: float
    z_score: float
    reason: str


@dataclass(frozen=True, slots=True)
class RegisteredBatchSource:
    """Raw telemetry bundle retained so a retracted suffix can be recomputed."""

    batch_id: str
    press_id: str
    policy_version: str
    window_start_ms: int
    window_end_ms: int
    micro_batch_size: int | None
    samples: tuple[CuringProbeSample, ...]
    source_digest: str


@dataclass(frozen=True, slots=True)
class CleanBatch:
    """One surviving batch after wrong-batch exclusion and spike curation."""

    batch_id: str
    press_id: str
    seq: int
    window_start_ms: int
    window_end_ms: int
    micro_batch_size: int | None
    samples: tuple[CuringProbeSample, ...]
    original_sample_count: int
    spike_exclusions: tuple[SpikeExclusion, ...] = ()


# ---------------------------------------------------------------------------
# Warnings and per-batch recomputation
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class UnderCureWarning:
    """Under-cure alert whose lifecycle follows recomputation results."""

    warning_id: str
    batch_id: str
    press_id: str
    policy_version: str
    revision: int
    severity: str  # "block" | "warning"
    verdict: str
    cure_eq: float
    threshold: float
    status: str  # "active" | "updated" | "cleared" | "retracted"
    reason: str
    updated_seq: int = 0


@dataclass(frozen=True, slots=True)
class BatchRecomputeResult:
    """Canonical recomputation outcome for one surviving frozen batch."""

    batch_id: str
    press_id: str
    seq: int
    policy_version: str
    revision: int
    verdict: str
    accepted: bool
    risk_level: str  # "high" | "medium" | "low"
    risk_score: float
    cure_eq: float
    reference_cure_eq: float
    parity_delta: float
    reduction_digest: str
    valid_count: int
    sample_count: int
    spike_count: int
    spike_sample_ids: tuple[str, ...]
    quarantined_cavities: tuple[str, ...]
    downweighted_cavities: tuple[str, ...]
    weights: tuple[float, float, float]
    bias: float
    cumulative_eta: float
    step_index: int
    compute_ms: float
    warning_transition: str  # "none" | "active" | "updated" | "cleared"


@dataclass(frozen=True, slots=True)
class SplitParityCase:
    """Parity of one arbitrary split/topology against the clean settlement."""

    split_name: str
    topology: str
    compared_batches: int
    max_weight_diff: float
    max_cure_diff: float
    max_parity_delta: float
    digest_matches: bool
    verdict_matches: bool
    passed: bool
    detail: str


@dataclass(frozen=True, slots=True)
class ReconciliationReport:
    """Full recompute-and-reconcile result for one retraction entry."""

    retracted_batch_id: str
    recovery_id: str
    policy_version: str
    fence_revision: int
    baseline_checkpoint_id: str | None
    clean_batch_ids: tuple[str, ...]
    excluded_batch_ids: tuple[str, ...]
    spike_exclusions: tuple[SpikeExclusion, ...]
    batch_results: tuple[BatchRecomputeResult, ...]
    split_cases: tuple[SplitParityCase, ...]
    parity_passed: bool
    canonical_digest: str
    final_weights: tuple[float, float, float]
    final_bias: float
    final_cumulative_eta: float
    final_step_index: int
    warnings_active: tuple[str, ...]
    warnings_cleared: tuple[str, ...]
    warnings_updated: tuple[str, ...]
    spike_filter_enabled: bool
    elapsed_ms: float
    peak_memory_kib: float


# ---------------------------------------------------------------------------
# Scope adjudication and execution
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RecoveryScopeDecision:
    """System-adjudicated recovery scope under the production budget."""

    mode: str  # "full" | "budgeted_partial" | "safety_first_partial" | "empty"
    selected_batch_ids: tuple[str, ...]
    deferred_batch_ids: tuple[str, ...]
    risk_order: tuple[str, ...]
    safety_cut_length: int
    budget_cut_length: int
    selected_sample_count: int
    estimated_elapsed_ms: float
    estimated_peak_memory_kib: float
    budget: RecoveryBudget
    rationale: str


@dataclass(frozen=True, slots=True)
class RecoveryEntry:
    """Ledger-facing restored account entry (plain primitives for the WAL)."""

    batch_id: str
    press_id: str
    policy_version: str
    verdict: str
    cure_eq: float
    payload_digest: str
    step_index: int
    weights: tuple[float, float, float]
    bias: float
    cumulative_eta: float


@dataclass(frozen=True, slots=True)
class RecoveryPlan:
    """Immutable, fence-bound plan produced by the read-only reconciliation."""

    recovery_id: str
    request_digest: str
    retracted_batch_id: str
    policy_version: str
    fence_revision: int
    baseline_checkpoint_id: str | None
    budget: RecoveryBudget
    scope: RecoveryScopeDecision
    reconciliation: ReconciliationReport
    entries: tuple[RecoveryEntry, ...]
    all_results: tuple[BatchRecomputeResult, ...]


@dataclass(frozen=True, slots=True)
class RecoveryReport:
    """Outcome of executing (or idempotently replaying) a recovery plan."""

    recovery_id: str
    status: str  # "applied" | "deduplicated"
    idempotent_replay: bool
    retracted_batch_id: str
    policy_version: str
    revision_before: int
    revision_after: int
    applied_batch_ids: tuple[str, ...]
    deferred_batch_ids: tuple[str, ...]
    reconciliation: ReconciliationReport | None
    scope: RecoveryScopeDecision | None
    warnings: tuple[UnderCureWarning, ...]
    elapsed_ms: float
    peak_memory_kib: float
    within_budget: bool
    budget_violations: tuple[str, ...]
    detail: str


class RecoveryVersionFenceError(OptimisticLockError):
    """Raised when a stale recovery result would overwrite a newer policy/ledger."""


class MissingBatchSourceError(RuntimeError):
    """Raised when a frozen batch has no retained raw telemetry to recompute."""
