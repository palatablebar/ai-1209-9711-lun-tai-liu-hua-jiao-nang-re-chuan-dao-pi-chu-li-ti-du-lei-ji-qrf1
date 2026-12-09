import tempfile
from pathlib import Path
import unittest

from bladder_cure_grad.vulcan_ledger_wal import (
    FrozenPolicyError,
    OptimisticLockError,
    PolicySnapshot,
    VulcanLedgerStore,
)


class TestVulcanLedgerWal(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = VulcanLedgerStore(":memory:")

    def tearDown(self) -> None:
        self.ledger.close()

    def test_idempotent_replay_returns_deduplicated_without_advancing_revision(self) -> None:
        r1 = self.ledger.commit_batch(
            batch_id="batch-01",
            press_id="p1",
            policy_version="vulcan-2026.1",
            expected_revision=1,
            payload_digest="dig-abc",
            verdict="accepted",
            cure_eq=1.05,
            new_weights=(0.14, 0.09, 0.07),
            new_bias=-0.01,
            cumulative_eta=0.045,
        )
        r2 = self.ledger.commit_batch(
            batch_id="batch-01",
            press_id="p1",
            policy_version="vulcan-2026.1",
            expected_revision=1,
            payload_digest="dig-abc",
            verdict="accepted",
            cure_eq=1.05,
            new_weights=(0.14, 0.09, 0.07),
            new_bias=-0.01,
            cumulative_eta=0.045,
        )
        self.assertEqual(r1.status, "committed")
        self.assertEqual(r2.status, "deduplicated")
        self.assertEqual(r2.revision, r1.revision)
        self.assertEqual(self.ledger.current_revision(), 2)

    def test_optimistic_lock_rejects_stale_revision(self) -> None:
        with self.assertRaises(OptimisticLockError):
            self.ledger.commit_batch(
                batch_id="batch-stale",
                press_id="p1",
                policy_version="vulcan-2026.1",
                expected_revision=99,
                payload_digest="dig-xyz",
                verdict="accepted",
                cure_eq=1.0,
                new_weights=(0.1, 0.1, 0.1),
                new_bias=0.0,
                cumulative_eta=0.01,
            )

    def test_rollback_freezes_superseded_batches_and_restores_checkpoint(self) -> None:
        self.ledger.commit_batch(
            batch_id="b-v1",
            press_id="p1",
            policy_version="vulcan-2026.1",
            expected_revision=1,
            payload_digest="d1",
            verdict="accepted",
            cure_eq=1.0,
            new_weights=(0.12, 0.08, 0.06),
            new_bias=-0.02,
            cumulative_eta=0.045,
        )
        self.ledger.publish_policy(PolicySnapshot("vulcan-2026.2", revision=2), expected_revision=2)
        self.ledger.commit_batch(
            batch_id="b-v2",
            press_id="p1",
            policy_version="vulcan-2026.2",
            expected_revision=3,
            payload_digest="d2",
            verdict="accepted",
            cure_eq=1.1,
            new_weights=(0.99, 0.99, 0.99),
            new_bias=0.5,
            cumulative_eta=0.09,
        )
        rb = self.ledger.rollback_policy(target_version="vulcan-2026.1", expected_revision=4)
        self.assertIn("b-v2", rb["frozen_batches"])
        ckpt = self.ledger.latest_checkpoint()
        self.assertEqual(ckpt.weights, (0.12, 0.08, 0.06))
        with self.assertRaises(FrozenPolicyError):
            self.ledger.commit_batch(
                batch_id="b-v2-late",
                press_id="p1",
                policy_version="vulcan-2026.2",
                expected_revision=rb["revision"],
                payload_digest="d3",
                verdict="accepted",
                cure_eq=1.0,
                new_weights=(0.5, 0.5, 0.5),
                new_bias=0.0,
                cumulative_eta=0.1,
            )

    def test_late_batch_retraction_freezes_dependent_checkpoints(self) -> None:
        self.ledger.commit_batch(
            batch_id="b-1",
            press_id="p1",
            policy_version="vulcan-2026.1",
            expected_revision=1,
            payload_digest="d1",
            verdict="accepted",
            cure_eq=1.0,
            new_weights=(0.2, 0.2, 0.2),
            new_bias=0.01,
            cumulative_eta=0.045,
        )
        self.ledger.commit_batch(
            batch_id="b-2",
            press_id="p1",
            policy_version="vulcan-2026.1",
            expected_revision=2,
            payload_digest="d2",
            verdict="accepted",
            cure_eq=1.02,
            new_weights=(0.3, 0.3, 0.3),
            new_bias=0.02,
            cumulative_eta=0.08,
        )
        res = self.ledger.retract_batch(batch_id="b-1", expected_revision=3)
        self.assertEqual(res["frozen_batches"], ["b-2"])
        self.assertEqual(res["restored_checkpoint_id"], "ckpt-0000")
        self.assertEqual(self.ledger.latest_checkpoint().weights, (0.15, 0.10, 0.08))

    def test_digest_mismatch_on_same_batch_id_raises(self) -> None:
        self.ledger.commit_batch(
            batch_id="b-dup",
            press_id="p1",
            policy_version="vulcan-2026.1",
            expected_revision=1,
            payload_digest="d-orig",
            verdict="accepted",
            cure_eq=1.0,
            new_weights=(0.14, 0.09, 0.07),
            new_bias=0.0,
            cumulative_eta=0.045,
        )
        with self.assertRaises(OptimisticLockError):
            self.ledger.commit_batch(
                batch_id="b-dup",
                press_id="p1",
                policy_version="vulcan-2026.1",
                expected_revision=2,
                payload_digest="d-tampered",
                verdict="accepted",
                cure_eq=1.0,
                new_weights=(0.14, 0.09, 0.07),
                new_bias=0.0,
                cumulative_eta=0.045,
            )

    def test_wal_file_persistence_reopens_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = str(Path(tmp) / "ledger.sqlite3")
            s1 = VulcanLedgerStore(db_file)
            s1.commit_batch(
                batch_id="persist-1",
                press_id="p1",
                policy_version="vulcan-2026.1",
                expected_revision=1,
                payload_digest="dp1",
                verdict="accepted",
                cure_eq=1.01,
                new_weights=(0.11, 0.11, 0.11),
                new_bias=-0.01,
                cumulative_eta=0.045,
            )
            s1.close()
            s2 = VulcanLedgerStore(db_file)
            try:
                summary = s2.get_state_summary()
                self.assertEqual(summary["revision"], 2)
                self.assertEqual(summary["weights"], [0.11, 0.11, 0.11])
            finally:
                s2.close()


if __name__ == "__main__":
    unittest.main()
