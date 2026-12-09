"""End-to-end curing batch orchestration, parity reconciliation, and audit trail."""

from dataclasses import replace
import hashlib
import json
from typing import Iterable

from bladder_cure_grad.cavity_zero_mask.service import CavityZeroMasker
from bladder_cure_grad.cure_eta_accum.service import CureEtaAccumulator
from bladder_cure_grad.press_cycle_in.contracts import CuringProbeSample, CycleWindowConfig
from bladder_cure_grad.press_cycle_in.service import PressCycleIngestor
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

    @property
    def ledger(self) -> VulcanLedgerStore:
        return self._ledger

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
        win_cfg = CycleWindowConfig(
            window_start_ms=window_start_ms, window_end_ms=window_end_ms,
            allow_late_ms=self._config.window_allow_late_ms, micro_batch_size=chunk_sz,
            pad_to_multiple=self._config.pad_to_multiple,
        )
        plan = PressCycleIngestor(win_cfg).ingest_batch(
            batch_id=batch_id, press_id=press_id, policy_version=active_policy.policy_version, raw_samples=list(samples)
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

    def retract_batch(self, batch_id: str, expected_revision: int | None = None, reason: str = "late_retraction") -> dict:
        rev = expected_revision if expected_revision is not None else self._ledger.current_revision()
        res = self._ledger.retract_batch(batch_id=batch_id, expected_revision=rev, reason=reason)
        for bid in [batch_id, *res.get("frozen_batches", ())]:
            if bid in self._reconciliations:
                new_status = "retracted" if bid == batch_id else "frozen"
                self._reconciliations[bid] = replace(self._reconciliations[bid], commit_status=new_status, frozen_flag=True)
        return res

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
        )
