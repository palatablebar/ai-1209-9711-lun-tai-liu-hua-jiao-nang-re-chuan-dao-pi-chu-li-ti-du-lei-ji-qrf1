"""Compensated fixed-scale 1e-8 integer reduction across press cavities and batches."""

import hashlib
import json
from typing import Iterable

from bladder_cure_grad.cavity_zero_mask.contracts import MaskedBatchResult, NormalizedProbe
from bladder_cure_grad.vulcan_ledger_wal.contracts import FrozenPolicyError, PolicySnapshot

from .contracts import (
    FIXED_SCALE,
    ExactAccumulatorState,
    ExactReductionOutput,
    ReducedCavityBucket,
)


class FixedScaleThermalReducer:
    """Deterministic exact reducer preserving parity across micro-batches and shards."""

    def __init__(self, scale: int = FIXED_SCALE) -> None:
        if scale <= 0:
            raise ValueError("scale must be > 0")
        self._scale = scale

    @property
    def scale(self) -> int:
        return self._scale

    def exact_sum(self, values: Iterable[float]) -> float:
        """Sum values using fixed-scale integer grid plus residual carry."""
        acc = ExactAccumulatorState()
        for val in values:
            acc.add(val, self._scale)
        return acc.value(self._scale)

    def _build_digest(
        self,
        policy_version: str,
        revision: int,
        valid_probes: list[NormalizedProbe],
        total_temp: float,
        total_press: float,
        total_flux: float,
    ) -> str:
        payload = {
            "policy_version": policy_version,
            "revision": revision,
            "count": len(valid_probes),
            "keys": [list(p.canonical_key()) for p in valid_probes],
            "sums": [round(total_temp, 8), round(total_press, 8), round(total_flux, 8)],
        }
        raw = json.dumps(payload, sort_keys=True).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:24]

    def _reduce_probes(
        self,
        batch_id: str,
        press_id: str,
        valid_probes: list[NormalizedProbe],
        policy: PolicySnapshot,
    ) -> ExactReductionOutput:
        valid_probes.sort(key=lambda p: p.canonical_key())

        by_cavity: dict[str, list[NormalizedProbe]] = {}
        for probe in valid_probes:
            by_cavity.setdefault(probe.cavity_id, []).append(probe)

        temp_acc = ExactAccumulatorState()
        press_acc = ExactAccumulatorState()
        flux_acc = ExactAccumulatorState()
        target_acc = ExactAccumulatorState()
        dur_acc = ExactAccumulatorState()
        buckets: list[ReducedCavityBucket] = []

        for cavity_id in sorted(by_cavity):
            items = by_cavity[cavity_id]
            c_temp = ExactAccumulatorState()
            c_press = ExactAccumulatorState()
            c_flux = ExactAccumulatorState()
            c_target = ExactAccumulatorState()
            c_dur = ExactAccumulatorState()

            for item in items:
                c_temp.add(item.scaled_temp_c * item.weight, self._scale)
                c_press.add(item.scaled_pressure_mpa * item.weight, self._scale)
                c_flux.add(item.scaled_flux * item.weight, self._scale)
                c_target.add(item.cure_target * item.weight, self._scale)
                c_dur.add(item.duration_s * item.weight, self._scale)

            temp_acc.merge(c_temp)
            press_acc.merge(c_press)
            flux_acc.merge(c_flux)
            target_acc.merge(c_target)
            dur_acc.merge(c_dur)

            cnt = len(items)
            s_t = c_temp.value(self._scale)
            s_p = c_press.value(self._scale)
            s_f = c_flux.value(self._scale)
            buckets.append(
                ReducedCavityBucket(
                    cavity_id=cavity_id,
                    policy_version=policy.policy_version,
                    revision=policy.revision,
                    valid_count=cnt,
                    sum_temp_c=s_t,
                    sum_pressure_mpa=s_p,
                    sum_flux=s_f,
                    sum_target=c_target.value(self._scale),
                    sum_duration_s=c_dur.value(self._scale),
                    mean_temp_c=s_t / cnt,
                    mean_pressure_mpa=s_p / cnt,
                    mean_flux=s_f / cnt,
                )
            )

        t_sum = temp_acc.value(self._scale)
        p_sum = press_acc.value(self._scale)
        f_sum = flux_acc.value(self._scale)
        digest = self._build_digest(
            policy.policy_version, policy.revision, valid_probes, t_sum, p_sum, f_sum
        )
        return ExactReductionOutput(
            batch_id=batch_id,
            press_id=press_id,
            policy_version=policy.policy_version,
            revision=policy.revision,
            valid_count=len(valid_probes),
            total_temp_c=t_sum,
            total_pressure_mpa=p_sum,
            total_flux=f_sum,
            total_target=target_acc.value(self._scale),
            total_duration_s=dur_acc.value(self._scale),
            cavity_buckets=tuple(buckets),
            ordered_probes=tuple(valid_probes),
            reduction_digest=digest,
        )

    def reduce_batch(
        self,
        masked: MaskedBatchResult,
        policy: PolicySnapshot,
    ) -> ExactReductionOutput:
        """Sort valid probes canonically and reduce per-cavity and batch totals."""
        if policy.frozen:
            raise FrozenPolicyError(f"cannot reduce under frozen policy {policy.policy_version}")
        if masked.policy_version != policy.policy_version or masked.revision != policy.revision:
            raise FrozenPolicyError(
                f"masked batch version {masked.policy_version}@{masked.revision} "
                f"mismatches active {policy.policy_version}@{policy.revision}"
            )

        valid_probes = [p for p in masked.probes if p.is_valid and not p.is_padding and p.weight > 0.0]
        return self._reduce_probes(masked.batch_id, masked.press_id, valid_probes, policy)

    def merge_shard_outputs(
        self,
        batch_id: str,
        press_id: str,
        shard_outputs: Iterable[ExactReductionOutput],
        policy: PolicySnapshot,
    ) -> ExactReductionOutput:
        """Combine multiple cavity-sharded reductions into one canonical output."""
        if policy.frozen:
            raise FrozenPolicyError(f"cannot merge under frozen policy {policy.policy_version}")
        combined_probes: list[NormalizedProbe] = []
        for shard in shard_outputs:
            if shard.policy_version != policy.policy_version or shard.revision != policy.revision:
                raise FrozenPolicyError("shard reduction version mismatch")
            combined_probes.extend(shard.ordered_probes)
        return self._reduce_probes(batch_id, press_id, combined_probes, policy)
