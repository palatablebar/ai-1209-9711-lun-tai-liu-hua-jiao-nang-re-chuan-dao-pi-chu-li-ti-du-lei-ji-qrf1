import unittest

from bladder_cure_grad.cavity_fuzz_bench import CavityFuzzBenchRunner
from bladder_cure_grad.press_cycle_in import CycleWindowConfig
from bladder_cure_grad.vulcan_ledger_wal import CheckpointState, PolicySnapshot


class TestCavityFuzzBench(unittest.TestCase):
    def setUp(self) -> None:
        self.runner = CavityFuzzBenchRunner()
        self.policy = PolicySnapshot(policy_version="vulcan-2026.1", revision=1)
        self.ckpt = CheckpointState("ckpt-0", "vulcan-2026.1", 1, 0, (0.15, 0.10, 0.08), 0.0, 0.0)

    def test_five_way_parity_all_modes_match(self) -> None:
        base_ts = 1_700_000_000_000
        samples = self.runner.generate_synthetic_samples(32, seed=5, base_ts_ms=base_ts)
        cfg = CycleWindowConfig(base_ts, base_ts + 10000, micro_batch_size=5, pad_to_multiple=True)
        report = self.runner.verify_five_way_parity(samples, cfg, self.policy, self.ckpt)
        self.assertTrue(report.passed)
        self.assertEqual(len(report.modes), 5)
        self.assertLessEqual(report.max_weight_diff, 1e-10)
        self.assertLessEqual(report.max_cure_diff, 1e-10)

    def test_five_way_parity_with_extreme_baseline_offset(self) -> None:
        base_ts = 1_700_000_000_000
        samples = self.runner.generate_synthetic_samples(24, seed=21, base_ts_ms=base_ts, temp_offset=15.0)
        cfg = CycleWindowConfig(base_ts, base_ts + 10000, micro_batch_size=3, pad_to_multiple=True)
        report = self.runner.verify_five_way_parity(samples, cfg, self.policy, self.ckpt)
        self.assertTrue(report.passed)

    def test_linear_benchmark_reports_bounded_memory_and_parity(self) -> None:
        bench = self.runner.run_linear_benchmark(items=200, batch_size=25)
        self.assertTrue(bench.parity_ok)
        self.assertGreater(bench.throughput_items_per_s, 0.0)
        self.assertGreater(bench.peak_memory_kib, 0.0)
        self.assertLess(bench.linear_ratio, 4.5)

    def test_fault_replay_all_cases_pass(self) -> None:
        cases = self.runner.run_fault_replay()
        self.assertGreaterEqual(len(cases), 4)
        self.assertTrue(all(c.passed for c in cases))

    def test_synthetic_sample_generator_is_deterministic(self) -> None:
        a = self.runner.generate_synthetic_samples(10, seed=123)
        b = self.runner.generate_synthetic_samples(10, seed=123)
        self.assertEqual(a, b)

    def test_empty_sample_parity_is_consistent(self) -> None:
        cfg = CycleWindowConfig(1000, 2000, micro_batch_size=4, pad_to_multiple=True)
        report = self.runner.verify_five_way_parity([], cfg, self.policy, self.ckpt)
        self.assertTrue(report.passed)
        self.assertEqual(report.modes[0].valid_count, 0)


if __name__ == "__main__":
    unittest.main()
