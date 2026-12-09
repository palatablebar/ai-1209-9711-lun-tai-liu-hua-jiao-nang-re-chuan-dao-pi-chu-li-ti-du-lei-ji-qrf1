import math
import unittest

from bladder_cure_grad.cavity_zero_mask import CavityZeroMasker, MaskConfig
from bladder_cure_grad.press_cycle_in import (
    CuringProbeSample,
    CycleWindowConfig,
    PressCycleIngestor,
)
from bladder_cure_grad.vulcan_ledger_wal import FrozenPolicyError, PolicySnapshot


class TestCavityZeroMask(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = PolicySnapshot(policy_version="vulcan-2026.1", revision=1, temp_scale=1.0)
        self.cfg = CycleWindowConfig(1000, 5000, micro_batch_size=4, pad_to_multiple=True)
        self.ingestor = PressCycleIngestor(self.cfg)
        self.masker = CavityZeroMasker(MaskConfig())

    def test_shifted_moments_resist_large_baseline_cancellation(self) -> None:
        samples = [
            CuringProbeSample("s1", "cav-A", "steam", 2000, 170.0, 2.0, 1_000_000_000.0),
            CuringProbeSample("s2", "cav-A", "steam", 2100, 170.0, 2.0, 1_000_000_002.0),
            CuringProbeSample("s3", "cav-A", "steam", 2200, 170.0, 2.0, 1_000_000_004.0),
        ]
        plan = self.ingestor.ingest_batch("m1", "p1", self.policy.policy_version, samples)
        masked = self.masker.apply_mask(plan, self.policy)
        self.assertAlmostEqual(masked.moments.mean_flux, 1_000_000_002.0, places=6)
        expected_std = math.sqrt((4.0 + 0.0 + 4.0) / 3.0)
        self.assertAlmostEqual(masked.moments.std_flux, expected_std, places=6)

    def test_zero_variance_uses_min_scale_floor(self) -> None:
        samples = [
            CuringProbeSample(f"s{i}", "cav-A", "steam", 2000 + i * 10, 165.0, 1.8, 40.0)
            for i in range(4)
        ]
        plan = self.ingestor.ingest_batch("m2", "p1", self.policy.policy_version, samples)
        masked = self.masker.apply_mask(plan, self.policy)
        self.assertGreaterEqual(masked.moments.std_temp_c, self.masker.config.min_scale_floor)
        self.assertGreaterEqual(masked.moments.std_pressure_mpa, self.masker.config.min_scale_floor)

    def test_missing_sentinel_and_non_finite_are_isolated(self) -> None:
        samples = [
            CuringProbeSample("ok", "cav-A", "steam", 2000, 166.0, 1.9, 41.0),
            CuringProbeSample("sent", "cav-A", "steam", 2100, -9999.0, 1.9, 41.0),
            CuringProbeSample("none", "cav-A", "steam", 2200, None, 1.9, 41.0),
            CuringProbeSample("nan", "cav-A", "steam", 2300, math.nan, 1.9, 41.0),
            CuringProbeSample("inf", "cav-A", "steam", 2400, 166.0, math.inf, 41.0),
        ]
        plan = self.ingestor.ingest_batch("m3", "p1", self.policy.policy_version, samples)
        masked = self.masker.apply_mask(plan, self.policy)
        self.assertEqual(masked.valid_count, 1)
        self.assertEqual(masked.sentinel_count, 2)
        self.assertEqual(masked.non_finite_count, 2)

    def test_padding_slots_contribute_zero_to_moments(self) -> None:
        s_unpadded = [
            CuringProbeSample("s1", "cav-A", "steam", 2000, 164.0, 1.8, 38.0),
            CuringProbeSample("s2", "cav-B", "steam", 2100, 168.0, 2.0, 42.0),
        ]
        plan_no_pad = PressCycleIngestor(
            CycleWindowConfig(1000, 5000, micro_batch_size=2, pad_to_multiple=False)
        ).ingest_batch("m4a", "p1", self.policy.policy_version, s_unpadded)
        plan_padded = self.ingestor.ingest_batch("m4b", "p1", self.policy.policy_version, s_unpadded)
        res_a = self.masker.apply_mask(plan_no_pad, self.policy)
        res_b = self.masker.apply_mask(plan_padded, self.policy)
        self.assertEqual(res_b.padding_count, 2)
        self.assertEqual(res_a.moments.mean_temp_c, res_b.moments.mean_temp_c)
        self.assertEqual(res_a.moments.std_temp_c, res_b.moments.std_temp_c)

    def test_policy_scaling_propagates_to_normalized_probes(self) -> None:
        scaled_pol = PolicySnapshot(
            policy_version="vulcan-2026.2",
            revision=2,
            temp_scale=1.02,
            pressure_scale=1.1,
            flux_scale=0.5,
        )
        samples = [CuringProbeSample("s1", "cav-A", "steam", 2000, 100.0, 2.0, 40.0)]
        plan = self.ingestor.ingest_batch("m5", "p1", scaled_pol.policy_version, samples)
        masked = self.masker.apply_mask(plan, scaled_pol)
        valid = [p for p in masked.probes if p.is_valid][0]
        self.assertAlmostEqual(valid.scaled_temp_c, 102.0)
        self.assertAlmostEqual(valid.scaled_pressure_mpa, 2.2)
        self.assertAlmostEqual(valid.scaled_flux, 20.0)

    def test_frozen_policy_raises_frozen_error(self) -> None:
        frozen_pol = PolicySnapshot(policy_version="vulcan-2026.1", revision=1, frozen=True)
        samples = [CuringProbeSample("s1", "cav-A", "steam", 2000, 165.0, 1.8, 40.0)]
        plan = self.ingestor.ingest_batch("m6", "p1", frozen_pol.policy_version, samples)
        with self.assertRaises(FrozenPolicyError):
            self.masker.apply_mask(plan, frozen_pol)


if __name__ == "__main__":
    unittest.main()
