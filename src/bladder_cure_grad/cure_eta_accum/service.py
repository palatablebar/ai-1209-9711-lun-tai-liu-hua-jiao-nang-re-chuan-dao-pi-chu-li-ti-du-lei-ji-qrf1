"""Piecewise Arrhenius heat-equivalent gradient accumulator with norm clipping."""

import math

from bladder_cure_grad.cavity_zero_mask.contracts import NormalizedProbe
from bladder_cure_grad.thermal_exact_red.contracts import (
    FIXED_SCALE,
    ExactAccumulatorState,
    ExactReductionOutput,
)
from bladder_cure_grad.vulcan_ledger_wal.contracts import (
    CheckpointState,
    FrozenPolicyError,
    PolicySnapshot,
)

from .contracts import (
    ArrheniusConfig,
    CavityCureContribution,
    GradAccumResult,
)


class CureEtaAccumulator:
    """Accumulates micro-batch thermal gradients using piecewise Arrhenius physics."""

    def __init__(self, config: ArrheniusConfig | None = None) -> None:
        self._config = config or ArrheniusConfig()

    @property
    def config(self) -> ArrheniusConfig:
        return self._config

    def piecewise_cure_rate(
        self,
        temp_c: float,
        pressure_mpa: float,
        policy: PolicySnapshot,
    ) -> tuple[float, str]:
        """Evaluate three-regime piecewise heat-equivalent reaction rate."""
        if temp_c < policy.activation_temp_c:
            baseline = 0.02 * max(0.0, temp_c - 60.0) / 100.0
            return baseline, "sub_activation"

        t_ref_k = self._config.ref_temp_c + 273.15
        pressure_boost = 1.0 + 0.08 * min(max(pressure_mpa, 0.0), 10.0)

        if temp_c < policy.overcure_temp_c:
            t_k = temp_c + 273.15
            raw_arg = (-self._config.activation_energy_j / self._config.gas_constant) * (
                (1.0 / t_k) - (1.0 / t_ref_k)
            )
            clamped = max(self._config.min_exp_arg, min(self._config.max_exp_arg, raw_arg))
            return math.exp(clamped) * pressure_boost, "active_cure"

        t_cap_k = policy.overcure_temp_c + 273.15
        cap_arg = (-self._config.activation_energy_j / self._config.gas_constant) * (
            (1.0 / t_cap_k) - (1.0 / t_ref_k)
        )
        clamped_cap = max(self._config.min_exp_arg, min(self._config.max_exp_arg, cap_arg))
        cap_rate = math.exp(clamped_cap) * pressure_boost
        excess_damp = 1.0 + 0.12 * math.log1p(temp_c - policy.overcure_temp_c)
        return cap_rate * excess_damp, "overcure_cap"

    def _probe_gradient(
        self,
        probe: NormalizedProbe,
        weights: tuple[float, float, float],
        bias: float,
        policy: PolicySnapshot,
    ) -> tuple[float, float, float, float, float, str]:
        rate, regime = self.piecewise_cure_rate(
            probe.scaled_temp_c, probe.scaled_pressure_mpa, policy
        )
        time_factor = max(0.0, probe.duration_s) / 10.0
        eq_cure = rate * time_factor

        f0 = (probe.scaled_temp_c - self._config.ref_temp_c) / 50.0
        f1 = probe.scaled_pressure_mpa / 2.5
        f2 = probe.scaled_flux / 100.0
        pred = weights[0] * f0 + weights[1] * f1 + weights[2] * f2 + bias + 0.5 * eq_cure
        err = pred - probe.cure_target
        w = probe.weight
        return (
            err * f0 * w,
            err * f1 * w,
            err * f2 * w,
            err * w,
            eq_cure * w,
            regime,
        )

    def accumulate_and_step(
        self,
        reduction: ExactReductionOutput,
        checkpoint: CheckpointState,
        policy: PolicySnapshot,
        micro_chunk_size: int = 8,
    ) -> GradAccumResult:
        """Accumulate unnormalized micro-batch gradients then apply unified clipped step."""
        if policy.frozen or checkpoint.frozen:
            raise FrozenPolicyError(
                f"cannot accumulate with frozen policy/checkpoint {policy.policy_version}"
            )
        if (
            reduction.policy_version != policy.policy_version
            or checkpoint.policy_version != policy.policy_version
            or reduction.revision != policy.revision
        ):
            raise FrozenPolicyError(
                f"version mismatch: red={reduction.policy_version}@{reduction.revision}, "
                f"ckpt={checkpoint.policy_version}, pol={policy.policy_version}@{policy.revision}"
            )
        if micro_chunk_size <= 0:
            raise ValueError("micro_chunk_size must be > 0")

        effective_eta = policy.base_eta / (1.0 + policy.step_decay * checkpoint.step_index)
        n_valid = reduction.valid_count
        if n_valid == 0:
            return GradAccumResult(
                batch_id=reduction.batch_id,
                policy_version=policy.policy_version,
                revision=policy.revision,
                next_step_index=checkpoint.step_index,
                effective_eta=effective_eta,
                batch_cure_eq=0.0,
                grad_norm=0.0,
                clipped=False,
                updated_weights=checkpoint.weights,
                updated_bias=checkpoint.bias,
                next_cumulative_eta=checkpoint.cumulative_eta,
                cavity_contributions=(),
                valid_count=0,
            )

        gw0_acc = ExactAccumulatorState()
        gw1_acc = ExactAccumulatorState()
        gw2_acc = ExactAccumulatorState()
        gb_acc = ExactAccumulatorState()
        eq_acc = ExactAccumulatorState()

        cav_acc: dict[str, tuple[ExactAccumulatorState, ExactAccumulatorState, ExactAccumulatorState, ExactAccumulatorState, ExactAccumulatorState, str]] = {}

        probes = reduction.ordered_probes
        for start in range(0, len(probes), micro_chunk_size):
            chunk = probes[start : start + micro_chunk_size]
            c_gw0 = ExactAccumulatorState()
            c_gw1 = ExactAccumulatorState()
            c_gw2 = ExactAccumulatorState()
            c_gb = ExactAccumulatorState()
            c_eq = ExactAccumulatorState()

            for probe in chunk:
                g0, g1, g2, gb, eq_val, regime = self._probe_gradient(
                    probe, checkpoint.weights, checkpoint.bias, policy
                )
                c_gw0.add(g0, FIXED_SCALE)
                c_gw1.add(g1, FIXED_SCALE)
                c_gw2.add(g2, FIXED_SCALE)
                c_gb.add(gb, FIXED_SCALE)
                c_eq.add(eq_val, FIXED_SCALE)

                entry = cav_acc.get(probe.cavity_id)
                if entry is None:
                    entry = (
                        ExactAccumulatorState(),
                        ExactAccumulatorState(),
                        ExactAccumulatorState(),
                        ExactAccumulatorState(),
                        ExactAccumulatorState(),
                        regime,
                    )
                    cav_acc[probe.cavity_id] = entry
                entry[0].add(g0, FIXED_SCALE)
                entry[1].add(g1, FIXED_SCALE)
                entry[2].add(g2, FIXED_SCALE)
                entry[3].add(gb, FIXED_SCALE)
                entry[4].add(eq_val, FIXED_SCALE)

            gw0_acc.merge(c_gw0)
            gw1_acc.merge(c_gw1)
            gw2_acc.merge(c_gw2)
            gb_acc.merge(c_gb)
            eq_acc.merge(c_eq)

        w0, w1, w2 = checkpoint.weights
        g0_mean = (gw0_acc.value(FIXED_SCALE) / n_valid) + self._config.ridge_l2 * w0
        g1_mean = (gw1_acc.value(FIXED_SCALE) / n_valid) + self._config.ridge_l2 * w1
        g2_mean = (gw2_acc.value(FIXED_SCALE) / n_valid) + self._config.ridge_l2 * w2
        gb_mean = gb_acc.value(FIXED_SCALE) / n_valid

        raw_norm = math.sqrt(g0_mean * g0_mean + g1_mean * g1_mean + g2_mean * g2_mean + gb_mean * gb_mean)
        clipped = raw_norm > policy.max_grad_norm and raw_norm > 0.0
        scale = (policy.max_grad_norm / raw_norm) if clipped else 1.0

        sg0 = g0_mean * scale
        sg1 = g1_mean * scale
        sg2 = g2_mean * scale
        sgb = gb_mean * scale

        new_weights = (
            w0 - effective_eta * sg0,
            w1 - effective_eta * sg1,
            w2 - effective_eta * sg2,
        )
        new_bias = checkpoint.bias - effective_eta * sgb
        batch_cure_eq = eq_acc.value(FIXED_SCALE) / n_valid

        contributions: list[CavityCureContribution] = []
        for cav_id in sorted(cav_acc):
            e0, e1, e2, eb, eeq, reg = cav_acc[cav_id]
            cnt = eeq.count
            contributions.append(
                CavityCureContribution(
                    cavity_id=cav_id,
                    equivalent_cure=eeq.value(FIXED_SCALE) / cnt,
                    grad_w=(
                        e0.value(FIXED_SCALE),
                        e1.value(FIXED_SCALE),
                        e2.value(FIXED_SCALE),
                    ),
                    grad_b=eb.value(FIXED_SCALE),
                    valid_count=cnt,
                    regime=reg,
                )
            )

        return GradAccumResult(
            batch_id=reduction.batch_id,
            policy_version=policy.policy_version,
            revision=policy.revision,
            next_step_index=checkpoint.step_index + 1,
            effective_eta=effective_eta,
            batch_cure_eq=batch_cure_eq,
            grad_norm=raw_norm,
            clipped=clipped,
            updated_weights=new_weights,
            updated_bias=new_bias,
            next_cumulative_eta=checkpoint.cumulative_eta + effective_eta,
            cavity_contributions=tuple(contributions),
            valid_count=n_valid,
        )
