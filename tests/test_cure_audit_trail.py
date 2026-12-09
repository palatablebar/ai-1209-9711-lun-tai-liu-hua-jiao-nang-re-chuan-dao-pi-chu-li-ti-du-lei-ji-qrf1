import unittest

from bladder_cure_grad.cure_audit_trail import CureAuditCoordinator
from bladder_cure_grad.press_cycle_in import CuringProbeSample
from bladder_cure_grad.vulcan_ledger_wal import (
    FrozenPolicyError,
    PolicySnapshot,
    VulcanLedgerStore,
)


class TestCureAuditTrail(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = VulcanLedgerStore(":memory:")
        self.coord = CureAuditCoordinator(self.ledger)
        self.base_ts = 1_700_000_000_000

    def tearDown(self) -> None:
        self.ledger.close()

    def _nominal_samples(self, temp: float = 168.0) -> list[CuringProbeSample]:
        return [
            CuringProbeSample(f"s{i}", f"cav-{i % 4}", "steam", self.base_ts + i * 50, temp, 2.0, 42.0, 0.9, duration_s=10.5)
            for i in range(8)
        ]

    def test_end_to_end_commit_records_zero_parity_delta(self) -> None:
        rec = self.coord.process_and_commit(
            batch_id="aud-1",
            press_id="p1",
            samples=self._nominal_samples(),
            window_start_ms=self.base_ts,
            window_end_ms=self.base_ts + 5000,
        )
        self.assertTrue(rec.accepted)
        self.assertEqual(rec.commit_status, "committed")
        self.assertLessEqual(rec.parity_delta, 1e-10)

    def test_undercure_block_preserves_weights_and_logs_audit(self) -> None:
        before = self.ledger.latest_checkpoint().weights
        rec = self.coord.process_and_commit(
            batch_id="aud-cold",
            press_id="p1",
            samples=self._nominal_samples(temp=142.0),
            window_start_ms=self.base_ts,
            window_end_ms=self.base_ts + 5000,
        )
        self.assertFalse(rec.accepted)
        self.assertEqual(rec.verdict, "undercure_blocked")
        self.assertEqual(self.ledger.latest_checkpoint().weights, before)

    def test_rollback_marks_audit_records_frozen_and_blocks_stale_policy(self) -> None:
        self.coord.publish_policy(PolicySnapshot("vulcan-2026.2", revision=1))
        self.coord.process_and_commit(
            batch_id="aud-v2",
            press_id="p1",
            samples=self._nominal_samples(),
            window_start_ms=self.base_ts,
            window_end_ms=self.base_ts + 5000,
        )
        self.coord.rollback_policy("vulcan-2026.1")
        report = self.coord.audit_report()
        self.assertEqual(report.frozen_count, 1)
        self.assertTrue(report.records[0].frozen_flag)
        with self.assertRaises(FrozenPolicyError):
            self.coord.process_and_commit(
                batch_id="aud-v2-stale",
                press_id="p1",
                samples=self._nominal_samples(),
                window_start_ms=self.base_ts,
                window_end_ms=self.base_ts + 5000,
                policy_version="vulcan-2026.2",
            )

    def test_retract_batch_propagates_to_audit_report(self) -> None:
        self.coord.process_and_commit(
            batch_id="aud-b1",
            press_id="p1",
            samples=self._nominal_samples(),
            window_start_ms=self.base_ts,
            window_end_ms=self.base_ts + 5000,
        )
        self.coord.process_and_commit(
            batch_id="aud-b2",
            press_id="p1",
            samples=self._nominal_samples(temp=170.0),
            window_start_ms=self.base_ts,
            window_end_ms=self.base_ts + 5000,
        )
        self.coord.retract_batch("aud-b1")
        report = self.coord.audit_report()
        self.assertEqual(report.retracted_count, 1)
        self.assertEqual(report.frozen_count, 1)

    def test_idempotent_duplicate_submission_via_coordinator(self) -> None:
        samples = self._nominal_samples()
        r1 = self.coord.process_and_commit(
            batch_id="aud-idem",
            press_id="p1",
            samples=samples,
            window_start_ms=self.base_ts,
            window_end_ms=self.base_ts + 5000,
        )
        r2 = self.coord.process_and_commit(
            batch_id="aud-idem",
            press_id="p1",
            samples=samples,
            window_start_ms=self.base_ts,
            window_end_ms=self.base_ts + 5000,
        )
        self.assertEqual(r1.commit_status, "committed")
        self.assertEqual(r2.commit_status, "deduplicated")

    def test_window_and_sentinel_counts_captured_in_reconciliation(self) -> None:
        samples = self._nominal_samples()[:4] + [
            CuringProbeSample("fut", "cav-A", "steam", self.base_ts + 99999, 168.0, 2.0, 42.0),
            CuringProbeSample("dead", "cav-A", "steam", self.base_ts + 100, -9999.0, 2.0, 42.0),
        ]
        rec = self.coord.process_and_commit(
            batch_id="aud-dirty",
            press_id="p1",
            samples=samples,
            window_start_ms=self.base_ts,
            window_end_ms=self.base_ts + 5000,
        )
        self.assertEqual(rec.rejected_count, 1)
        self.assertEqual(rec.sentinel_count, 1)
        self.assertEqual(rec.valid_count, 4)


if __name__ == "__main__":
    unittest.main()
