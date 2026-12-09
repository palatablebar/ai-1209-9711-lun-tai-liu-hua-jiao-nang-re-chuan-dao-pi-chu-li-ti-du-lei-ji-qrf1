import unittest

from bladder_cure_grad.cavity_zero_mask import CavityZeroMasker
from bladder_cure_grad.cure_eta_accum import CureEtaAccumulator
from bladder_cure_grad.press_cycle_in import (
    CuringProbeSample,
    CycleWindowConfig,
    PressCycleIngestor,
)
from bladder_cure_grad.thermal_exact_red import FixedScaleThermalReducer
from bladder_cure_grad.undercure_arbiter import UndercureArbiter
from bladder_cure_grad.vulcan_ledger_wal import (
    CheckpointState,
    FrozenPolicyError,
    PolicySnapshot,
)


class TestUndercureArbiter(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = PolicySnapshot(policy_version="vulcan-2026.1", revision=1, undercure_min_eq=0.82)
        self.ckpt = CheckpointState("ckpt-0", "vulcan-2026.1", 1, 0, (0.15, 0.10, 0.08), 0.0, 0.0)
        self.masker = CavityZeroMasker()
        self.reducer = FixedScaleThermalReducer()
        self.accum = CureEtaAccumulator()
        self.arbiter = UndercureArbiter()

    def _run_to_grad(self, samples: list[CuringProbeSample]):
        plan = PressCycleIngestor(CycleWindowConfig(1000, 5000)).ingest_batch(
            "arb", "p1", self.policy.policy_version, samples
        )
        red = self.reducer.reduce_batch(self.masker.apply_mask(plan, self.policy), self.policy)
        grad = self.accum.accumulate_and_step(red, self.ckpt, self.policy)
        return red, grad

    def test_nominal_batch_is_accepted(self) -> None:
        samples = [
            CuringProbeSample(f"s{i}", f"cav-{i % 4}", "steam", 1200 + i * 20, 168.0, 2.0, 42.0, 0.9, duration_s=10.5)
            for i in range(8)
        ]
        red, grad = self._run_to_grad(samples)
        dec = self.arbiter.arbitrate(red, grad, self.policy, reference_cure_eq=grad.batch_cure_eq)
        self.assertTrue(dec.accepted)
        self.assertEqual(dec.verdict, "accepted")

    def test_undercure_batch_is_intercepted(self) -> None:
        samples = [
            CuringProbeSample(f"s{i}", f"cav-{i % 2}", "steam", 1200 + i * 20, 145.0, 1.5, 25.0, 0.9, duration_s=8.0)
            for i in range(4)
        ]
        red, grad = self._run_to_grad(samples)
        dec = self.arbiter.arbitrate(red, grad, self.policy)
        self.assertFalse(dec.accepted)
        self.assertEqual(dec.verdict, "undercure_blocked")

    def test_outlier_cavity_quarantined_while_long_tail_downweighted(self) -> None:
        samples = [
            CuringProbeSample("n1", "cav-1", "steam", 1200, 168.0, 2.0, 42.0, duration_s=10.0),
            CuringProbeSample("n2", "cav-2", "steam", 1200, 168.2, 2.0, 42.0, duration_s=10.0),
            CuringProbeSample("n3", "cav-3", "steam", 1200, 167.8, 2.0, 42.0, duration_s=10.0),
            CuringProbeSample("n4", "cav-4", "steam", 1200, 168.1, 2.0, 42.0, duration_s=10.0),
            CuringProbeSample("tail", "cav-tail", "steam", 1200, 161.5, 1.9, 39.0, duration_s=10.0),
            CuringProbeSample("dead", "cav-fault", "steam", 1200, 105.0, 1.2, 10.0, duration_s=10.0),
        ]
        red, grad = self._run_to_grad(samples)
        dec = self.arbiter.arbitrate(red, grad, self.policy)
        self.assertIn("cav-fault", dec.quarantined_cavities)
        self.assertIn("cav-tail", dec.downweighted_cavities)
        self.assertTrue(dec.accepted)
        self.assertEqual(dec.verdict, "accepted_with_quarantine")

    def test_parity_drift_rejection(self) -> None:
        samples = [
            CuringProbeSample("n1", "cav-1", "steam", 1200, 168.0, 2.0, 42.0, duration_s=10.0),
            CuringProbeSample("n2", "cav-2", "steam", 1200, 168.0, 2.0, 42.0, duration_s=10.0),
        ]
        red, grad = self._run_to_grad(samples)
        dec = self.arbiter.arbitrate(red, grad, self.policy, reference_cure_eq=grad.batch_cure_eq + 1e-3)
        self.assertFalse(dec.accepted)
        self.assertEqual(dec.verdict, "parity_drift_rejected")

    def test_empty_masked_batch_returns_noop(self) -> None:
        red, grad = self._run_to_grad([])
        dec = self.arbiter.arbitrate(red, grad, self.policy)
        self.assertFalse(dec.accepted)
        self.assertEqual(dec.verdict, "empty_masked_noop")

    def test_stale_policy_version_raises_frozen_error(self) -> None:
        samples = [CuringProbeSample("n1", "cav-1", "steam", 1200, 168.0, 2.0, 42.0, duration_s=10.0)]
        red, grad = self._run_to_grad(samples)
        stale = PolicySnapshot(policy_version="vulcan-2026.2", revision=2)
        with self.assertRaises(FrozenPolicyError):
            self.arbiter.arbitrate(red, grad, stale)


if __name__ == "__main__":
    unittest.main()
