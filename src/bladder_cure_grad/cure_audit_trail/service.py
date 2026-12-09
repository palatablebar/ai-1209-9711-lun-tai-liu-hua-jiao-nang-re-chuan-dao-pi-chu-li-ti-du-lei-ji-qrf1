"""End-to-end curing batch orchestration, parity reconciliation, and audit trail."""

from dataclasses import asdict, replace
import hashlib
import json
from typing import Iterable

from bladder_cure_grad.cavity_zero_mask.service import CavityZeroMasker
from bladder_cure_grad.cure_eta_accum.service import CureEtaAccumulator
from bladder_cure_grad.press_cycle_in.contracts import CuringProbeSample, CycleWindowConfig
from bladder_cure_grad.press_cycle_in.service import PressCycleIngestor
from bladder_cure_grad.retraction_reconcile.contracts import (
    RecoveryBudget,
    RecoveryPlan,
    RecoveryReport,
    UnderCureWarning,
)
from bladder_cure_grad.retraction_reconcile.service import (
    BatchSourceRegistry,
    RetractionReconciler,
    WarningBoard,
)
from bladder_cure_grad.thermal_exact_red.service import FixedScaleThermalReducer
from bladder_cure_grad.undercure_arbiter.service import UndercureArbiter
from bladder_cure_grad.vulcan_ledger_wal.contracts import FrozenPolicyError, PolicySnapshot
from bladder_cure_grad.vulcan_ledger_wal.service import VulcanLedgerStore

from .contracts import AuditTrailReport, BatchPipelineConfig, ReconciliationRecord


class CureAuditCoordinator:
    """Coordinates version-bound ingestion, exact reduction, arbitration, and WAL audit."""

    def __init__(
        self,
        ledger: VulcanLedgerStore,
        config: BatchPipelineConfig | None = None,
        masker: CavityZeroMasker | None = None,
        reducer: FixedScaleThermalReducer | None = None,
        accumulator: CureEtaAccumulator | None = None,
        arbiter: UndercureArbiter | None = None,
    ) -> None:
        self._ledger = ledger
        self._config = config or BatchPipelineConfig()
        self._masker = masker or CavityZeroMasker()
        self._reducer = reducer or FixedScaleThermalReducer()
        self._accumulator = accumulator or CureEtaAccumulator()
        self._arbiter = arbiter or UndercureArbiter()
        self._reconciliations: dict[str, ReconciliationRecord] = {}
        self._source_registry = BatchSourceRegistry(ledger)
        self._warning_board = WarningBoard()
        self._reconciler = RetractionReconciler(
            ledger,
            masker=self._masker,
            reducer=self._reducer,
            accumulator=self._accumulator,
            arbiter=self._arbiter,
            sources=self._source_registry,
            warnings=self._warning_board,
        )
        self._retraction_scopes: dict[str, tuple[str, ...]] = {}

    @property
    def ledger(self) -> VulcanLedgerStore:
        return self._ledger

    @property
    def source_registry(self) -> BatchSourceRegistry:
        return self._source_registry

    @property
    def warning_board(self) -> WarningBoard:
        return self._warning_board

    @property
    def warnings(self) -> tuple[UnderCureWarning, ...]:
        return tuple(self._warning_board.list())

    @property
    def reconciler(self) -> RetractionReconciler:
        return self._reconciler

    def register_batch_source(
        self,
        batch_id: str,
        *,
        press_id: str,
        samples: Iterable[CuringProbeSample],
        window_start_ms: int,
        window_end_ms: int,
        micro_batch_size: int | None = None,
        policy_version: str | None = None,
    ):
        """Retain raw telemetry for later retraction-triggered recomputation."""
        active = self._ledger.active_policy()
        return self._source_registry.register(
            batch_id=batch_id,
            press_id=press_id,
            samples=samples,
            window_start_ms=window_start_ms,
            window_end_ms=window_end_ms,
            micro_batch_size=micro_batch_size,
            policy_version=policy_version or active.policy_version,
        )

    def _compute_payload_digest(
        self, batch_id: str, press_id: str, policy_version: str, reduction_digest: str, valid_count: int
    ) -> str:
        raw = json.dumps(
            {
                "batch_id": batch_id, "press_id": press_id, "policy_version": policy_version,
                "reduction_digest": reduction_digest, "valid_count": valid_count,
            },
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:24]

    def process_and_commit(
        self, *, batch_id: str, press_id: str, samples: Iterable[CuringProbeSample],
        window_start_ms: int, window_end_ms: int, expected_revision: int | None = None,
        policy_version: str | None = None, micro_batch_size: int | None = None,
    ) -> ReconciliationRecord:
        """Run full thermal curing pipeline and commit idempotently with reconciliation."""
        active_policy = self._ledger.active_policy()
        target_policy = policy_version or active_policy.policy_version
        if target_policy != active_policy.policy_version or active_policy.frozen:
            raise FrozenPolicyError(
                f"batch {batch_id} targets inactive/frozen policy {target_policy}; active is {active_policy.policy_version}"
            )
        exp_rev = expected_revision if expected_revision is not None else self._ledger.current_revision()
        checkpoint = self._ledger.latest_checkpoint(active_policy.policy_version)
        chunk_sz = micro_batch_size or self._config.micro_batch_size
        sample_list = list(samples)
        win_cfg = CycleWindowConfig(
            window_start_ms=window_start_ms, window_end_ms=window_end_ms,
            allow_late_ms=self._config.window_allow_late_ms, micro_batch_size=chunk_sz,
            pad_to_multiple=self._config.pad_to_multiple,
        )
        self._source_registry.register(
            batch_id=batch_id, press_id=press_id, samples=sample_list,
            window_start_ms=window_start_ms, window_end_ms=window_end_ms,
            micro_batch_size=chunk_sz, policy_version=active_policy.policy_version,
        )
        plan = PressCycleIngestor(win_cfg).ingest_batch(
            batch_id=batch_id, press_id=press_id, policy_version=active_policy.policy_version, raw_samples=sample_list
        )
        masked = self._masker.apply_mask(plan, active_policy)
        reduction = self._reducer.reduce_batch(masked, active_policy)
        grad_micro = self._accumulator.accumulate_and_step(reduction, checkpoint, active_policy, micro_chunk_size=chunk_sz)
        grad_single = self._accumulator.accumulate_and_step(reduction, checkpoint, active_policy, micro_chunk_size=1)
        decision = self._arbiter.arbitrate(reduction, grad_micro, active_policy, reference_cure_eq=grad_single.batch_cure_eq)

        payload_digest = self._compute_payload_digest(
            batch_id, press_id, active_policy.policy_version, reduction.reduction_digest, reduction.valid_count
        )
        next_w = grad_micro.updated_weights if decision.accepted else checkpoint.weights
        next_b = grad_micro.updated_bias if decision.accepted else checkpoint.bias
        next_eta = grad_micro.next_cumulative_eta if decision.accepted else checkpoint.cumulative_eta

        receipt = self._ledger.commit_batch(
            batch_id=batch_id, press_id=press_id, policy_version=active_policy.policy_version,
            expected_revision=exp_rev, payload_digest=payload_digest, verdict=decision.verdict,
            cure_eq=decision.effective_cure_eq, new_weights=next_w, new_bias=next_b, cumulative_eta=next_eta,
        )
        if receipt.status == "deduplicated" and batch_id in self._reconciliations:
            return replace(self._reconciliations[batch_id], commit_status="deduplicated")

        record = ReconciliationRecord(
            batch_id=batch_id, press_id=press_id, policy_version=receipt.policy_version,
            revision=receipt.revision, commit_status=receipt.status, verdict=receipt.verdict,
            accepted=decision.accepted, raw_count=plan.total_raw, valid_count=masked.valid_count,
            rejected_count=len(plan.rejected), padding_count=masked.padding_count,
            sentinel_count=masked.sentinel_count, non_finite_count=masked.non_finite_count,
            pre_cure_eq=grad_single.batch_cure_eq, post_cure_eq=decision.effective_cure_eq,
            parity_delta=decision.parity_delta, quarantined_cavities=decision.quarantined_cavities,
            downweighted_cavities=decision.downweighted_cavities, checkpoint_id=receipt.checkpoint_id,
            reduction_digest=reduction.reduction_digest, frozen_flag=False,
        )
        self._reconciliations[batch_id] = record
        if decision.verdict == "undercure_blocked":
            self._warning_board.upsert(
                UnderCureWarning(
                    warning_id=f"warn-{batch_id}",
                    batch_id=batch_id,
                    press_id=press_id,
                    policy_version=active_policy.policy_version,
                    revision=receipt.revision,
                    severity="block",
                    verdict=decision.verdict,
                    cure_eq=round(decision.effective_cure_eq, 8),
                    threshold=active_policy.undercure_min_eq,
                    status="active",
                    reason=decision.reason,
                    updated_seq=receipt.revision,
                )
            )
        return record

    def publish_policy(self, policy: PolicySnapshot, expected_revision: int | None = None) -> PolicySnapshot:
        rev = expected_revision if expected_revision is not None else self._ledger.current_revision()
        return self._ledger.publish_policy(policy, rev)

    def rollback_policy(self, target_version: str, expected_revision: int | None = None, reason: str = "operator_rollback") -> dict:
        rev = expected_revision if expected_revision is not None else self._ledger.current_revision()
        res = self._ledger.rollback_policy(target_version=target_version, expected_revision=rev, reason=reason)
        for bid in res.get("frozen_batches", ()):
            if bid in self._reconciliations:
                self._reconciliations[bid] = replace(self._reconciliations[bid], commit_status="frozen", frozen_flag=True)
        return res

    def retract_batch(
        self,
        batch_id: str,
        expected_revision: int | None = None,
        reason: str = "late_retraction",
        *,
        reconcile: bool = False,
        recovery_id: str | None = None,
        recovery_budget: RecoveryBudget | None = None,
        spike_filter_enabled: bool = True,
    ) -> dict:
        """Retract a batch, propagate the freeze, and optionally run the
        recompute reconciliation that restores the clean surviving suffix."""
        rev = expected_revision if expected_revision is not None else self._ledger.current_revision()
        res = self._ledger.retract_batch(batch_id=batch_id, expected_revision=rev, reason=reason)
        frozen_ids = tuple(res.get("frozen_batches", ()))
        self._retraction_scopes[batch_id] = frozen_ids
        for bid in [batch_id, *frozen_ids]:
            if bid in self._reconciliations:
                new_status = "retracted" if bid == batch_id else "frozen"
                self._reconciliations[bid] = replace(self._reconciliations[bid], commit_status=new_status, frozen_flag=True)
        self._warning_board.mark(batch_id, "retracted", reason=f"batch retracted: {reason}")

        if reconcile:
            report = self.reconcile_retraction(
                batch_id,
                recovery_id=recovery_id,
                budget=recovery_budget,
                expected_revision=res["revision"],
                candidate_ids=frozen_ids,
                spike_filter_enabled=spike_filter_enabled,
            )
            res["recovery"] = asdict(report) if isinstance(report, RecoveryReport) else asdict(report)
        return res

    # -- Retraction-triggered recompute reconciliation ----------------------

    def plan_recovery(
        self,
        retracted_batch_id: str,
        *,
        recovery_id: str | None = None,
        budget: RecoveryBudget | None = None,
        expected_revision: int | None = None,
        candidate_ids: Iterable[str] | None = None,
        spike_filter_enabled: bool = True,
    ) -> RecoveryPlan:
        """Read-only clean recompute, split parity, and scope adjudication."""
        return self._reconciler.plan_recovery(
            retracted_batch_id,
            recovery_id=recovery_id,
            budget=budget,
            expected_revision=expected_revision,
            candidate_ids=tuple(candidate_ids) if candidate_ids is not None else None,
            spike_filter_enabled=spike_filter_enabled,
        )

    def execute_recovery(self, plan: RecoveryPlan) -> RecoveryReport:
        """Apply a planned recovery through the fenced idempotent WAL path."""
        return self._reconciler.execute_recovery(plan)

    def retry_recovery(self, recovery_id: str) -> RecoveryReport:
        """Retry a recovery idempotently without re-posting accounts."""
        return self._reconciler.retry_recovery(recovery_id)

    def reconcile_retraction(
        self,
        batch_id: str,
        *,
        recovery_id: str | None = None,
        budget: RecoveryBudget | None = None,
        expected_revision: int | None = None,
        candidate_ids: Iterable[str] | None = None,
        spike_filter_enabled: bool = True,
        apply: bool = True,
    ) -> RecoveryReport | RecoveryPlan:
        """Recompute the frozen suffix at the retraction entry and reconcile.

        The retracted wrong batch and curated abnormal spikes are excluded;
        arbitrary splits must match the canonical clean settlement. Under-cure
        warnings are updated from the recomputed verdicts, retries deduplicate,
        and a newer policy revision fences stale results out of the ledger.
        """
        target = self._ledger.get_batch(batch_id)
        if target is None:
            raise ValueError(f"unknown batch_id: {batch_id}")

        explicit_ids = tuple(candidate_ids) if candidate_ids is not None else None
        if target.status != "retracted":
            ret = self.retract_batch(batch_id, expected_revision=expected_revision)
            expected_revision = ret["revision"]
            if explicit_ids is None:
                explicit_ids = tuple(ret.get("frozen_batches", ()))
        elif explicit_ids is None:
            explicit_ids = self._retraction_scopes.get(batch_id)

        return self._reconciler.recover(
            batch_id,
            recovery_id=recovery_id,
            budget=budget,
            expected_revision=expected_revision,
            candidate_ids=explicit_ids,
            spike_filter_enabled=spike_filter_enabled,
            apply=apply,
        )

    # Descriptive aliases for the retraction entry point.
    retract_and_reconcile = reconcile_retraction
    reconcile_after_retraction = reconcile_retraction
    recompute_after_retraction = reconcile_retraction
    recover_retraction = reconcile_retraction

    def audit_report(self, limit: int = 50) -> AuditTrailReport:
        """Build synchronized audit trail view from WAL ledger and reconciliations."""
        batches = self._ledger.list_batches(limit=limit)
        records: list[ReconciliationRecord] = []
        frozen_cnt = 0
        retracted_cnt = 0

        for b in batches:
            is_frozen = b.status in {"frozen", "retracted"}
            if b.status == "frozen":
                frozen_cnt += 1
            elif b.status == "retracted":
                retracted_cnt += 1
            if b.batch_id in self._reconciliations:
                records.append(replace(self._reconciliations[b.batch_id], commit_status=b.status, frozen_flag=is_frozen))
            else:
                records.append(
                    ReconciliationRecord(
                        batch_id=b.batch_id, press_id=b.press_id, policy_version=b.policy_version,
                        revision=b.revision, commit_status=b.status, verdict=b.verdict,
                        accepted=b.verdict.startswith("accepted"), raw_count=0, valid_count=0,
                        rejected_count=0, padding_count=0, sentinel_count=0, non_finite_count=0,
                        pre_cure_eq=b.cure_eq, post_cure_eq=b.cure_eq, parity_delta=0.0,
                        quarantined_cavities=(), downweighted_cavities=(), checkpoint_id=b.checkpoint_id,
                        reduction_digest=b.payload_digest, frozen_flag=is_frozen,
                    )
                )

        return AuditTrailReport(
            state_summary=self._ledger.get_state_summary(), records=tuple(records),
            events=tuple(self._ledger.list_audit_events(limit=limit)),
            frozen_count=frozen_cnt, retracted_count=retracted_cnt,
            warnings=tuple(self._warning_board.list()),
        )
