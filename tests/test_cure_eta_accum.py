import math
import unittest

from bladder_cure_grad.cavity_zero_mask import CavityZeroMasker
from bladder_cure_grad.cure_eta_accum import CureEtaAccumulator
from bladder_cure_grad.press_cycle_in import (
    CuringProbeSample,
    CycleWindowConfig,
    PressCycleIngestor,
)
from bladder_cure_grad.thermal_exact_red import FixedScaleThermalReducer
from bladder_cure_grad.vulcan_ledger_wal import (
    CheckpointState,
    FrozenPolicyError,
    PolicySnapshot,
)


class TestCureEtaAccum(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = PolicySnapshot(policy_version="vulcan-2026.1", revision=1, max_grad_norm=2.0)
        self.ckpt = CheckpointState(
            checkpoint_id="ckpt-0000",
            policy_version="vulcan-2026.1",
            revision=1,
            step_index=0,
            weights=(0.15, 0.10, 0.08),
            bias=0.0,
            cumulative_eta=0.0,
        )
        self.accum = CureEtaAccumulator()
        self.masker = CavityZeroMasker()
        self.reducer = FixedScaleThermalReducer()

    def _reduce_samples(self, samples: list[CuringProbeSample], chunk: int = 4):
        plan = PressCycleIngestor(
            CycleWindowConfig(1000, 5000, micro_batch_size=chunk, pad_to_multiple=True)
        ).ingest_batch("acc", "p1", self.policy.policy_version, samples)
        masked = self.masker.apply_mask(plan, self.policy)
        return self.reducer.reduce_batch(masked, self.policy)

    def test_piecewise_arrhenius_regimes_are_finite_and_ordered(self) -> None:
        r_low, reg_low = self.accum.piecewise_cure_rate(110.0, 1.8, self.policy)
        r_mid, reg_mid = self.accum.piecewise_cure_rate(168.0, 1.8, self.policy)
        r_high, reg_high = self.accum.piecewise_cure_rate(260.0, 1.8, self.policy)
        self.assertEqual(reg_low, "sub_activation")
        self.assertEqual(reg_mid, "active_cure")
        self.assertEqual(reg_high, "overcure_cap")
        self.assertTrue(all(math.isfinite(x) for x in (r_low, r_mid, r_high)))
        self.assertLess(r_low, r_mid)
        self.assertLess(r_mid, r_high)

    def test_micro_batch_matches_single_and_full_batch_gradient(self) -> None:
        samples = [
            CuringProbeSample(f"s{i}", f"cav-{i % 3}", "steam", 1000 + i * 50, 165.0 + i * 0.4, 1.9, 41.0, 0.9)
            for i in range(10)
        ]
        red = self._reduce_samples(samples, chunk=3)
        res_single = self.accum.accumulate_and_step(red, self.ckpt, self.policy, micro_chunk_size=1)
        res_micro = self.accum.accumulate_and_step(red, self.ckpt, self.policy, micro_chunk_size=3)
        res_full = self.accum.accumulate_and_step(red, self.ckpt, self.policy, micro_chunk_size=10)
        self.assertEqual(res_single.updated_weights, res_micro.updated_weights)
        self.assertEqual(res_single.updated_weights, res_full.updated_weights)
        self.assertEqual(res_single.batch_cure_eq, res_full.batch_cure_eq)

    def test_all_padding_batch_produces_zero_update(self) -> None:
        samples = [
            CuringProbeSample("p1", "cav-A", "steam", 1200, 168.0, 2.0, 42.0, is_padding=True),
        ]
        red = self._reduce_samples(samples, chunk=4)
        res = self.accum.accumulate_and_step(red, self.ckpt, self.policy, micro_chunk_size=4)
        self.assertEqual(res.valid_count, 0)
        self.assertEqual(res.updated_weights, self.ckpt.weights)
        self.assertEqual(res.next_step_index, self.ckpt.step_index)

    def test_gradient_norm_clipping_bounds_large_residuals(self) -> None:
        tight_pol = PolicySnapshot(policy_version="vulcan-2026.1", revision=1, max_grad_norm=0.25, base_eta=1.0)
        samples = [
            CuringProbeSample("s1", "cav-A", "steam", 1200, 215.0, 4.0, 180.0, 0.1),
        ]
        red = self._reduce_samples(samples, chunk=1)
        res = self.accum.accumulate_and_step(red, self.ckpt, tight_pol, micro_chunk_size=1)
        self.assertTrue(res.clipped)
        delta_norm = math.sqrt(sum((a - b) ** 2 for a, b in zip(res.updated_weights, self.ckpt.weights)) + (res.updated_bias - self.ckpt.bias) ** 2)
        self.assertLessEqual(delta_norm, 0.2500001)

    def test_step_decay_reduces_effective_eta_at_higher_steps(self) -> None:
        samples = [CuringProbeSample("s1", "cav-A", "steam", 1200, 168.0, 2.0, 42.0)]
        red = self._reduce_samples(samples, chunk=1)
        step0 = self.accum.accumulate_and_step(red, self.ckpt, self.policy)
        later_ckpt = CheckpointState("ckpt-1", "vulcan-2026.1", 1, 10, self.ckpt.weights, 0.0, 0.2)
        step10 = self.accum.accumulate_and_step(red, later_ckpt, self.policy)
        self.assertGreater(step0.effective_eta, step10.effective_eta)

    def test_frozen_checkpoint_or_version_mismatch_is_rejected(self) -> None:
        samples = [CuringProbeSample("s1", "cav-A", "steam", 1200, 168.0, 2.0, 42.0)]
        red = self._reduce_samples(samples, chunk=1)
        frozen_ckpt = CheckpointState("ckpt-f", "vulcan-2026.1", 1, 0, (0.1, 0.1, 0.1), 0.0, 0.0, frozen=True)
        with self.assertRaises(FrozenPolicyError):
            self.accum.accumulate_and_step(red, frozen_ckpt, self.policy)


if __name__ == "__main__":
    unittest.main()
