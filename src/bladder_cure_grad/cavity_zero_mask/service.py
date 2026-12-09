"""Thermal sensor normalization, dead-probe isolation, and padding zero-masking."""

import math
from typing import Sequence

from bladder_cure_grad.press_cycle_in.contracts import CuringProbeSample, IngestBatchPlan
from bladder_cure_grad.vulcan_ledger_wal.contracts import FrozenPolicyError, PolicySnapshot

from .contracts import (
    MaskConfig,
    MaskedBatchResult,
    NormalizedProbe,
    ProbeMoments,
)


class CavityZeroMasker:
    """Applies versioned probe scaling while isolating padding and faulty probes."""

    def __init__(self, config: MaskConfig | None = None) -> None:
        self._config = config or MaskConfig()

    @property
    def config(self) -> MaskConfig:
        return self._config

    def _is_missing_or_bad(self, value: float | None, low: float | None = None, high: float | None = None) -> str | None:
        if value is None:
            return "sentinel_missing"
        if not math.isfinite(value):
            return "non_finite_reading"
        if abs(value - self._config.sentinel_value) <= 1e-9:
            return "sentinel_missing"
        if low is not None and value < low:
            return "out_of_physical_bounds"
        if high is not None and value > high:
            return "out_of_physical_bounds"
        return None

    def _shifted_mean_std(self, values: Sequence[float]) -> tuple[float, float]:
        """Compute anchor-shifted mean and variance with minimum scale floor."""
        n = len(values)
        if n == 0:
            return 0.0, self._config.min_scale_floor
        anchor = values[0]
        delta_sum = 0.0
        comp = 0.0
        for v in values:
            diff = v - anchor
            t = delta_sum + diff
            if abs(delta_sum) >= abs(diff):
                comp += (delta_sum - t) + diff
            else:
                comp += (diff - t) + delta_sum
            delta_sum = t
        mean_delta = (delta_sum + comp) / n
        mean_val = anchor + mean_delta

        sq_sum = 0.0
        sq_comp = 0.0
        for v in values:
            centered = (v - anchor) - mean_delta
            sq = centered * centered
            t = sq_sum + sq
            if abs(sq_sum) >= abs(sq):
                sq_comp += (sq_sum - t) + sq
            else:
                sq_comp += (sq - t) + sq_sum
            sq_sum = t
        variance = max(0.0, (sq_sum + sq_comp) / n)
        std_val = max(math.sqrt(variance), self._config.min_scale_floor)
        return mean_val, std_val

    def _mask_single_sample(
        self,
        sample: CuringProbeSample,
        policy: PolicySnapshot,
    ) -> NormalizedProbe:
        if sample.is_padding:
            return NormalizedProbe(
                sample_id=sample.sample_id,
                cavity_id=sample.cavity_id,
                channel=sample.channel,
                cycle_ts_ms=sample.cycle_ts_ms,
                scaled_temp_c=0.0,
                scaled_pressure_mpa=0.0,
                scaled_flux=0.0,
                cure_target=0.0,
                duration_s=0.0,
                weight=0.0,
                is_valid=False,
                is_padding=True,
                isolation_reason="padding_slot",
            )

        temp_err = self._is_missing_or_bad(
            sample.steam_temp_c, self._config.temp_min_c, self._config.temp_max_c
        )
        press_err = self._is_missing_or_bad(
            sample.nitrogen_mpa, self._config.pressure_min_mpa, self._config.pressure_max_mpa
        )
        flux_err = self._is_missing_or_bad(sample.bladder_flux)
        dur_err = self._is_missing_or_bad(sample.duration_s, 0.0, 86400.0)
        target_val = 0.85 if sample.cure_target is None else sample.cure_target
        target_err = self._is_missing_or_bad(target_val, 0.0, 5.0)

        reason = temp_err or press_err or flux_err or dur_err or target_err
        if reason is not None:
            return NormalizedProbe(
                sample_id=sample.sample_id,
                cavity_id=sample.cavity_id,
                channel=sample.channel,
                cycle_ts_ms=sample.cycle_ts_ms,
                scaled_temp_c=0.0,
                scaled_pressure_mpa=0.0,
                scaled_flux=0.0,
                cure_target=0.0,
                duration_s=0.0,
                weight=0.0,
                is_valid=False,
                is_padding=False,
                isolation_reason=reason,
            )

        assert sample.steam_temp_c is not None
        assert sample.nitrogen_mpa is not None
        assert sample.bladder_flux is not None
        return NormalizedProbe(
            sample_id=sample.sample_id,
            cavity_id=sample.cavity_id,
            channel=sample.channel,
            cycle_ts_ms=sample.cycle_ts_ms,
            scaled_temp_c=sample.steam_temp_c * policy.temp_scale,
            scaled_pressure_mpa=sample.nitrogen_mpa * policy.pressure_scale,
            scaled_flux=sample.bladder_flux * policy.flux_scale,
            cure_target=float(target_val),
            duration_s=float(sample.duration_s),
            weight=1.0,
            is_valid=True,
            is_padding=False,
            isolation_reason=None,
        )

    def apply_mask(
        self,
        plan: IngestBatchPlan,
        policy: PolicySnapshot,
    ) -> MaskedBatchResult:
        """Normalize and isolate probes from an ingested batch under policy version."""
        if policy.frozen:
            raise FrozenPolicyError(f"cannot normalize with frozen policy {policy.policy_version}")
        if plan.policy_version != policy.policy_version:
            raise FrozenPolicyError(
                f"batch policy {plan.policy_version} mismatches active {policy.policy_version}"
            )

        probes: list[NormalizedProbe] = []
        valid_temps: list[float] = []
        valid_press: list[float] = []
        valid_flux: list[float] = []
        padding_count = 0
        sentinel_count = 0
        non_finite_count = 0

        for chunk in plan.chunks:
            for sample in chunk.samples:
                norm = self._mask_single_sample(sample, policy)
                probes.append(norm)
                if norm.is_padding:
                    padding_count += 1
                elif not norm.is_valid:
                    if norm.isolation_reason == "non_finite_reading":
                        non_finite_count += 1
                    else:
                        sentinel_count += 1
                else:
                    valid_temps.append(norm.scaled_temp_c)
                    valid_press.append(norm.scaled_pressure_mpa)
                    valid_flux.append(norm.scaled_flux)

        mean_t, std_t = self._shifted_mean_std(valid_temps)
        mean_p, std_p = self._shifted_mean_std(valid_press)
        mean_f, std_f = self._shifted_mean_std(valid_flux)

        moments = ProbeMoments(
            count=len(valid_temps),
            mean_temp_c=mean_t,
            std_temp_c=std_t,
            mean_pressure_mpa=mean_p,
            std_pressure_mpa=std_p,
            mean_flux=mean_f,
            std_flux=std_f,
        )
        return MaskedBatchResult(
            batch_id=plan.batch_id,
            press_id=plan.press_id,
            policy_version=policy.policy_version,
            revision=policy.revision,
            probes=tuple(probes),
            moments=moments,
            valid_count=len(valid_temps),
            padding_count=padding_count,
            sentinel_count=sentinel_count,
            non_finite_count=non_finite_count,
        )
