"""Under-cure risk gate, long-tail cavity down-weighting, and parity arbiter."""

import math
from typing import Sequence

from bladder_cure_grad.cure_eta_accum.contracts import CavityCureContribution, GradAccumResult
from bladder_cure_grad.thermal_exact_red.contracts import ExactReductionOutput
from bladder_cure_grad.vulcan_ledger_wal.contracts import FrozenPolicyError, PolicySnapshot

from .contracts import (
    ArbiterConfig,
    ArbiterDecision,
    CavityVerdict,
)


class UndercureArbiter:
    """Arbitrates under-cure risk, separates long-tail lag from faults, and checks parity."""

    def __init__(self, config: ArbiterConfig | None = None) -> None:
        self._config = config or ArbiterConfig()

    @property
    def config(self) -> ArbiterConfig:
        return self._config

    def _robust_center_and_scale(self, values: Sequence[float]) -> tuple[float, float]:
        n = len(values)
        if n == 0:
            return 0.0, self._config.min_scale_floor
        ordered = sorted(values)
        mid = n // 2
        if n % 2 == 1:
            median = ordered[mid]
        else:
            median = 0.5 * (ordered[mid - 1] + ordered[mid])
        abs_devs = sorted(abs(v - median) for v in ordered)
        mad = abs_devs[mid] if n % 2 == 1 else 0.5 * (abs_devs[mid - 1] + abs_devs[mid])
        scale = max(1.4826 * mad, self._config.min_scale_floor)
        return median, scale

    def _classify_cavity(
        self,
        contrib: CavityCureContribution,
        center: float,
        scale: float,
        policy: PolicySnapshot,
    ) -> CavityVerdict:
        z_score = (contrib.equivalent_cure - center) / scale
        abs_z = abs(z_score)

        if contrib.equivalent_cure < 0.0 or not math.isfinite(contrib.equivalent_cure):
            return CavityVerdict(
                cavity_id=contrib.cavity_id,
                cure_eq=contrib.equivalent_cure,
                z_score=z_score,
                status="quarantined",
                applied_weight=0.0,
                reason="invalid_cure_reading",
            )

        if abs_z >= self._config.outlier_z_threshold and contrib.equivalent_cure < 0.30 * policy.undercure_min_eq:
            return CavityVerdict(
                cavity_id=contrib.cavity_id,
                cure_eq=contrib.equivalent_cure,
                z_score=z_score,
                status="quarantined",
                applied_weight=0.0,
                reason="severe_cold_cavity_fault",
            )

        if abs_z >= self._config.outlier_z_threshold and contrib.regime == "overcure_cap":
            return CavityVerdict(
                cavity_id=contrib.cavity_id,
                cure_eq=contrib.equivalent_cure,
                z_score=z_score,
                status="quarantined",
                applied_weight=0.0,
                reason="runaway_thermal_spike",
            )

        if abs_z >= self._config.long_tail_z_threshold:
            return CavityVerdict(
                cavity_id=contrib.cavity_id,
                cure_eq=contrib.equivalent_cure,
                z_score=z_score,
                status="long_tail_downweighted",
                applied_weight=self._config.long_tail_weight,
                reason="slow_shoulder_thermal_lag_preserved",
            )

        return CavityVerdict(
            cavity_id=contrib.cavity_id,
            cure_eq=contrib.equivalent_cure,
            z_score=z_score,
            status="nominal",
            applied_weight=1.0,
            reason="within_nominal_band",
        )

    def arbitrate(
        self,
        reduction: ExactReductionOutput,
        grad_result: GradAccumResult,
        policy: PolicySnapshot,
        *,
        reference_cure_eq: float | None = None,
    ) -> ArbiterDecision:
        """Evaluate cavity outliers, parity drift, and under-cure interception."""
        if policy.frozen:
            raise FrozenPolicyError(f"cannot arbitrate under frozen policy {policy.policy_version}")
        if (
            reduction.policy_version != policy.policy_version
            or grad_result.policy_version != policy.policy_version
            or reduction.revision != policy.revision
            or grad_result.revision != policy.revision
        ):
            raise FrozenPolicyError("policy version/revision mismatch across reduction and gradient")

        if reduction.valid_count == 0 or grad_result.valid_count == 0:
            return ArbiterDecision(
                batch_id=reduction.batch_id,
                policy_version=policy.policy_version,
                revision=policy.revision,
                verdict="empty_masked_noop",
                accepted=False,
                effective_cure_eq=0.0,
                parity_delta=0.0,
                quarantined_cavities=(),
                downweighted_cavities=(),
                cavity_verdicts=(),
                reason="no_valid_probes_after_masking",
            )

        contribs = grad_result.cavity_contributions
        center, scale = self._robust_center_and_scale([c.equivalent_cure for c in contribs])

        verdicts: list[CavityVerdict] = []
        quarantined: list[str] = []
        downweighted: list[str] = []
        weighted_sum = 0.0
        total_weight = 0.0

        for contrib in contribs:
            cv = self._classify_cavity(contrib, center, scale, policy)
            verdicts.append(cv)
            if cv.status == "quarantined":
                quarantined.append(cv.cavity_id)
            elif cv.status == "long_tail_downweighted":
                downweighted.append(cv.cavity_id)
            if cv.applied_weight > 0.0:
                eff_w = cv.applied_weight * contrib.valid_count
                weighted_sum += contrib.equivalent_cure * eff_w
                total_weight += eff_w

        effective_cure_eq = (weighted_sum / total_weight) if total_weight > 0.0 else 0.0
        parity_delta = (
            abs(grad_result.batch_cure_eq - reference_cure_eq)
            if reference_cure_eq is not None
            else 0.0
        )

        if parity_delta > self._config.parity_tolerance:
            return ArbiterDecision(
                batch_id=reduction.batch_id,
                policy_version=policy.policy_version,
                revision=policy.revision,
                verdict="parity_drift_rejected",
                accepted=False,
                effective_cure_eq=effective_cure_eq,
                parity_delta=parity_delta,
                quarantined_cavities=tuple(quarantined),
                downweighted_cavities=tuple(downweighted),
                cavity_verdicts=tuple(verdicts),
                reason=f"parity_delta {parity_delta:.3e} exceeds {self._config.parity_tolerance:.3e}",
            )

        if effective_cure_eq < policy.undercure_min_eq:
            return ArbiterDecision(
                batch_id=reduction.batch_id,
                policy_version=policy.policy_version,
                revision=policy.revision,
                verdict="undercure_blocked",
                accepted=False,
                effective_cure_eq=effective_cure_eq,
                parity_delta=parity_delta,
                quarantined_cavities=tuple(quarantined),
                downweighted_cavities=tuple(downweighted),
                cavity_verdicts=tuple(verdicts),
                reason=f"effective_cure_eq {effective_cure_eq:.4f} < min {policy.undercure_min_eq:.4f}",
            )

        verdict_code = "accepted_with_quarantine" if quarantined else "accepted"
        return ArbiterDecision(
            batch_id=reduction.batch_id,
            policy_version=policy.policy_version,
            revision=policy.revision,
            verdict=verdict_code,
            accepted=True,
            effective_cure_eq=effective_cure_eq,
            parity_delta=parity_delta,
            quarantined_cavities=tuple(quarantined),
            downweighted_cavities=tuple(downweighted),
            cavity_verdicts=tuple(verdicts),
            reason="cure_degree_verified",
        )
