import unittest

from bladder_cure_grad.press_cycle_in import (
    CuringProbeSample,
    CycleWindowConfig,
    PressCycleIngestor,
)


class TestPressCycleIn(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = CycleWindowConfig(
            window_start_ms=10000,
            window_end_ms=20000,
            allow_late_ms=2000,
            micro_batch_size=3,
            pad_to_multiple=True,
        )
        self.ingestor = PressCycleIngestor(self.cfg)

    def test_future_window_leakage_is_blocked(self) -> None:
        samples = [
            CuringProbeSample("s1", "cav-A", "steam", 15000, 165.0, 1.8, 40.0),
            CuringProbeSample("s2", "cav-A", "steam", 20001, 166.0, 1.8, 40.0),
        ]
        plan = self.ingestor.ingest_batch("b1", "p1", "vulcan-2026.1", samples)
        self.assertEqual(len(plan.valid_samples), 1)
        self.assertEqual(len(plan.rejected), 1)
        self.assertEqual(plan.rejected[0].reason, "future_window_leak")

    def test_expired_late_sample_rejected_while_grace_accepted(self) -> None:
        samples = [
            CuringProbeSample("grace", "cav-A", "steam", 8000, 165.0, 1.8, 40.0),
            CuringProbeSample("too-old", "cav-A", "steam", 7999, 165.0, 1.8, 40.0),
        ]
        plan = self.ingestor.ingest_batch("b2", "p1", "vulcan-2026.1", samples)
        self.assertEqual([s.sample_id for s in plan.valid_samples], ["grace"])
        self.assertEqual(plan.rejected[0].reason, "expired_late_sample")

    def test_canonical_sort_ignores_input_order(self) -> None:
        s1 = CuringProbeSample("id-2", "cav-B", "steam", 12000, 165.0, 1.8, 40.0)
        s2 = CuringProbeSample("id-1", "cav-A", "nitrogen", 12000, 164.0, 1.9, 39.0)
        s3 = CuringProbeSample("id-3", "cav-A", "steam", 11000, 166.0, 1.8, 41.0)
        p_a = self.ingestor.ingest_batch("b3", "p1", "vulcan-2026.1", [s1, s2, s3])
        p_b = self.ingestor.ingest_batch("b3", "p1", "vulcan-2026.1", [s3, s1, s2])
        self.assertEqual([s.sample_id for s in p_a.valid_samples], ["id-1", "id-3", "id-2"])
        self.assertEqual(p_a.valid_samples, p_b.valid_samples)

    def test_padding_to_micro_batch_multiple(self) -> None:
        samples = [
            CuringProbeSample("s1", "cav-A", "steam", 11000, 165.0, 1.8, 40.0),
            CuringProbeSample("s2", "cav-B", "steam", 12000, 166.0, 1.8, 41.0),
            CuringProbeSample("s3", "cav-C", "steam", 13000, 167.0, 1.8, 42.0),
            CuringProbeSample("s4", "cav-D", "steam", 14000, 168.0, 1.8, 43.0),
        ]
        plan = self.ingestor.ingest_batch("b4", "p1", "vulcan-2026.1", samples)
        self.assertEqual(len(plan.chunks), 2)
        self.assertEqual(plan.chunks[0].valid_count, 3)
        self.assertEqual(plan.chunks[1].valid_count, 1)
        self.assertEqual(plan.chunks[1].padding_count, 2)
        self.assertEqual(plan.total_padding, 2)

    def test_explicit_padding_input_produces_zero_valid_samples(self) -> None:
        pad_only = [
            CuringProbeSample("pad-0", "cav-A", "steam", 15000, 165.0, 1.8, 40.0, is_padding=True),
            CuringProbeSample("pad-1", "cav-B", "steam", 15000, 165.0, 1.8, 40.0, is_padding=True),
        ]
        plan = self.ingestor.ingest_batch("b5", "p1", "vulcan-2026.1", pad_only)
        self.assertEqual(len(plan.valid_samples), 0)
        self.assertEqual(plan.chunks[0].valid_count, 0)
        self.assertTrue(all(s.is_padding for s in plan.chunks[0].samples))

    def test_split_by_cavity_shards_preserves_all_valid_samples(self) -> None:
        samples = [
            CuringProbeSample(f"s-{i}", f"cav-{i % 4}", "steam", 11000 + i * 100, 165.0, 1.8, 40.0)
            for i in range(8)
        ]
        plan = self.ingestor.ingest_batch("b6", "p1", "vulcan-2026.1", samples)
        shards = self.ingestor.split_by_cavity_shards(plan, shard_count=2)
        self.assertEqual(len(shards), 2)
        combined = sorted(
            [s for sp in shards for s in sp.valid_samples],
            key=lambda s: s.canonical_key(),
        )
        self.assertEqual(tuple(combined), plan.valid_samples)


if __name__ == "__main__":
    unittest.main()
