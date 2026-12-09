import random
import unittest

from bladder_cure_grad.cavity_zero_mask import CavityZeroMasker
from bladder_cure_grad.press_cycle_in import (
    CuringProbeSample,
    CycleWindowConfig,
    PressCycleIngestor,
)
from bladder_cure_grad.thermal_exact_red import FixedScaleThermalReducer
from bladder_cure_grad.vulcan_ledger_wal import FrozenPolicyError, PolicySnapshot


class TestThermalExactRed(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = PolicySnapshot(policy_version="vulcan-2026.1", revision=1)
        self.reducer = FixedScaleThermalReducer()
        self.masker = CavityZeroMasker()

    def test_compensated_fixed_scale_avoids_large_offset_cancellation(self) -> None:
        values = [1_000_000_000.0, 1e-4, -1_000_000_000.0, 2e-4, 3e-8]
        total = self.reducer.exact_sum(values)
        self.assertAlmostEqual(total, 0.00030003, places=10)

    def test_permutation_and_micro_batch_size_invariance(self) -> None:
        samples = [
            CuringProbeSample(f"s{i}", f"cav-{i % 3}", "steam", 1000 + i * 20, 164.0 + i * 0.17, 1.85, 41.3)
            for i in range(11)
        ]
        shuffled = list(samples)
        random.Random(7).shuffle(shuffled)

        plan_a = PressCycleIngestor(CycleWindowConfig(1000, 5000, micro_batch_size=1)).ingest_batch(
            "r2a", "p1", self.policy.policy_version, samples
        )
        plan_b = PressCycleIngestor(
            CycleWindowConfig(1000, 5000, micro_batch_size=4, pad_to_multiple=True)
        ).ingest_batch("r2b", "p1", self.policy.policy_version, shuffled)

        red_a = self.reducer.reduce_batch(self.masker.apply_mask(plan_a, self.policy), self.policy)
        red_b = self.reducer.reduce_batch(self.masker.apply_mask(plan_b, self.policy), self.policy)
        self.assertEqual(red_a.total_temp_c, red_b.total_temp_c)
        self.assertEqual(red_a.total_flux, red_b.total_flux)
        self.assertEqual(red_a.reduction_digest, red_b.reduction_digest)

    def test_shard_merge_matches_single_batch_reduction(self) -> None:
        samples = [
            CuringProbeSample(f"s{i}", f"cav-{i % 4}", "nitrogen", 1000 + i * 10, 165.2 + i * 0.05, 2.0, 42.1)
            for i in range(12)
        ]
        ingestor = PressCycleIngestor(CycleWindowConfig(1000, 5000, micro_batch_size=4))
        plan = ingestor.ingest_batch("r3", "p1", self.policy.policy_version, samples)
        full_red = self.reducer.reduce_batch(self.masker.apply_mask(plan, self.policy), self.policy)

        shard_plans = ingestor.split_by_cavity_shards(plan, shard_count=3)
        shard_reds = [
            self.reducer.reduce_batch(self.masker.apply_mask(sp, self.policy), self.policy)
            for sp in shard_plans
        ]
        merged = self.reducer.merge_shard_outputs("r3", "p1", shard_reds, self.policy)
        self.assertEqual(full_red.reduction_digest, merged.reduction_digest)
        self.assertEqual(full_red.total_temp_c, merged.total_temp_c)
        self.assertEqual(full_red.cavity_buckets, merged.cavity_buckets)

    def test_empty_or_padding_only_reduction_produces_zero_totals(self) -> None:
        plan = PressCycleIngestor(CycleWindowConfig(1000, 5000, micro_batch_size=3, pad_to_multiple=True)).ingest_batch(
            "r4", "p1", self.policy.policy_version, []
        )
        red = self.reducer.reduce_batch(self.masker.apply_mask(plan, self.policy), self.policy)
        self.assertEqual(red.valid_count, 0)
        self.assertEqual(red.total_temp_c, 0.0)
        self.assertEqual(red.cavity_buckets, ())

    def test_cavity_buckets_are_sorted_deterministically(self) -> None:
        samples = [
            CuringProbeSample("1", "cav-Z", "steam", 1000, 165.0, 1.8, 40.0),
            CuringProbeSample("2", "cav-A", "steam", 1000, 166.0, 1.9, 41.0),
        ]
        plan = PressCycleIngestor(CycleWindowConfig(1000, 5000)).ingest_batch(
            "r5", "p1", self.policy.policy_version, samples
        )
        red = self.reducer.reduce_batch(self.masker.apply_mask(plan, self.policy), self.policy)
        self.assertEqual([b.cavity_id for b in red.cavity_buckets], ["cav-A", "cav-Z"])

    def test_version_mismatch_between_masked_and_policy_raises(self) -> None:
        samples = [CuringProbeSample("1", "cav-A", "steam", 1000, 165.0, 1.8, 40.0)]
        plan = PressCycleIngestor(CycleWindowConfig(1000, 5000)).ingest_batch(
            "r6", "p1", self.policy.policy_version, samples
        )
        masked = self.masker.apply_mask(plan, self.policy)
        newer_pol = PolicySnapshot(policy_version="vulcan-2026.2", revision=2)
        with self.assertRaises(FrozenPolicyError):
            self.reducer.reduce_batch(masked, newer_pol)


if __name__ == "__main__":
    unittest.main()
