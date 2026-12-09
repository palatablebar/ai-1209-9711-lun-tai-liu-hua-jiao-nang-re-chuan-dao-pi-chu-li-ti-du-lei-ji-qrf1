"""Tests for retraction-entry recompute reconciliation and scoped recovery.

Covers the six acceptance criteria from the incident brief:
1. recompute reconciliation at the retraction entry;
2. wrong-batch + spike exclusion and arbitrary-split parity with the clean
   one-shot settlement;
3. under-cure warnings updated from recomputation;
4. retry idempotency (no double posting);
5. policy-version change fences stale old results;
6. system-adjudicated recovery scope with elapsed/peak-memory budget.
"""

import random
import tempfile
import unittest
from pathlib import Path

from bladder_cure_grad import (
    CureAuditCoordinator,
    RecoveryBudget,
    RecoveryVersionFenceError,
    RetractionReconciler,
    VulcanLedgerStore,
)
from bladder_cure_grad.cli import main as cli_main, run_fault_replay, run_recovery_demo
from bladder_cure_grad.http_api import VulcanServiceApp
from bladder_cure_grad.press_cycle_in import CuringProbeSample
from bladder_cure_grad.retraction_reconcile import (
    RecoveryReconciler,
    SpikeFilter,
    UnderCureWarning,
)
from bladder_cure_grad.retraction_recovery.service import RetractionReconciler as AliasReconciler
from bladder_cure_grad.recovery import RecoveryReconciler as ModuleAliasReconciler
from bladder_cure_grad.vulcan_ledger_wal import OptimisticLockError, PolicySnapshot


BASE_TS = 1_700_000_000_000
WINDOW_END = BASE_TS + 10_000


def nominal_samples(prefix: str, *, temp: float = 168.0, count: int = 12,
                    pressure: float = 2.0, flux: float = 42.0,
                    duration_s: float = 10.5) -> list[CuringProbeSample]:
    """Constant-readings multi-cavity nominal batch (filter no-ops on it)."""
    return [
        CuringProbeSample(
            sample_id=f"{prefix}-s{i:02d}",
            cavity_id=f"cav-{i % 4}",
            channel="steam",
            cycle_ts_ms=BASE_TS + i * 50,
            steam_temp_c=temp,
            nitrogen_mpa=pressure,
            bladder_flux=flux,
            cure_target=0.9,
            duration_s=duration_s,
        )
        for i in range(count)
    ]


def cold_samples(prefix: str = "cold", count: int = 8) -> list[CuringProbeSample]:
    return [
        CuringProbeSample(
            sample_id=f"{prefix}-s{i}",
            cavity_id=f"cav-{i % 2}",
            channel="steam",
            cycle_ts_ms=BASE_TS + i * 50,
            steam_temp_c=142.0,
            nitrogen_mpa=1.5,
            bladder_flux=25.0,
            cure_target=0.9,
            duration_s=8.0,
        )
        for i in range(count)
    ]


class RetractionReconcileTest(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = VulcanLedgerStore(":memory:")
        self.coord = CureAuditCoordinator(self.ledger)

    def tearDown(self) -> None:
        self.ledger.close()

    def _commit_scenario(self) -> tuple[tuple[str, ...], list[str]]:
        """bad drifted batch first, then three surviving shifts (one cold)."""
        bad = nominal_samples("bad", count=12)
        bad[3] = CuringProbeSample(
            sample_id="bad-s03", cavity_id="cav-3", channel="steam",
            cycle_ts_ms=BASE_TS + 150, steam_temp_c=168.0, nitrogen_mpa=11.8,
            bladder_flux=42.0, cure_target=0.9, duration_s=10.5,
        )
        self.coord.process_and_commit(
            batch_id="bad-drift", press_id="press-A1", samples=bad,
            window_start_ms=BASE_TS, window_end_ms=WINDOW_END,
        )
        survivors = ["shift-1", "shift-2", "shift-cold"]
        self.coord.process_and_commit(
            batch_id="shift-1", press_id="press-A1",
            samples=nominal_samples("shift-1", temp=168.0),
            window_start_ms=BASE_TS, window_end_ms=WINDOW_END,
        )
        self.coord.process_and_commit(
            batch_id="shift-2", press_id="press-A1",
            samples=nominal_samples("shift-2", temp=169.0),
            window_start_ms=BASE_TS, window_end_ms=WINDOW_END,
        )
        self.coord.process_and_commit(
            batch_id="shift-cold", press_id="press-A1", samples=cold_samples("shift-cold"),
            window_start_ms=BASE_TS, window_end_ms=WINDOW_END,
        )
        ret = self.coord.retract_batch("bad-drift")
        return tuple(ret["frozen_batches"]), survivors

    # -- 1+2: entry reconciliation and clean-settlement parity --------------

    def test_reconcile_restores_suffix_and_matches_clean_reference_settlement(self) -> None:
        frozen, survivors = self._commit_scenario()
        self.assertEqual(set(frozen), set(survivors))
        self.assertEqual(self.ledger.get_batch("shift-1").status, "frozen")

        report = self.coord.reconcile_retraction("bad-drift", candidate_ids=frozen)
        self.assertEqual(report.status, "applied")
        self.assertEqual(set(report.applied_batch_ids), set(survivors))
        self.assertEqual(report.deferred_batch_ids, ())
        self.assertTrue(report.within_budget, report.budget_violations)
        self.assertGreater(report.peak_memory_kib, 0.0)

        recon = report.reconciliation
        self.assertIsNotNone(recon)
        self.assertTrue(recon.parity_passed)
        self.assertGreaterEqual(len(recon.split_cases), 5)
        for case in recon.split_cases:
            self.assertTrue(case.passed, f"{case.split_name}: {case.detail}")
            self.assertEqual(case.max_weight_diff, 0.0)
            self.assertEqual(case.max_cure_diff, 0.0)
            self.assertTrue(case.digest_matches)

        # Ledger is unfrozen and counts are exactly retracted=1 / committed=3.
        summary = self.ledger.get_state_summary()
        self.assertEqual(summary["batch_counts"], {"committed": 3, "retracted": 1})
        audit = self.coord.audit_report()
        self.assertEqual(audit.frozen_count, 0)
        self.assertEqual(audit.retracted_count, 1)

        # Strongest parity check: a fresh clean ledger settling exactly the
        # surviving batches in order from genesis must produce identical
        # accounts and verdicts.
        ref_ledger = VulcanLedgerStore(":memory:")
        ref_coord = CureAuditCoordinator(ref_ledger)
        try:
            ref_samples = {
                "shift-1": nominal_samples("shift-1", temp=168.0),
                "shift-2": nominal_samples("shift-2", temp=169.0),
                "shift-cold": cold_samples("shift-cold"),
            }
            for bid in survivors:
                ref_coord.process_and_commit(
                    batch_id=bid, press_id="press-A1", samples=ref_samples[bid],
                    window_start_ms=BASE_TS, window_end_ms=WINDOW_END,
                )
            ref_state = ref_ledger.get_state_summary()
            self.assertEqual(tuple(summary["weights"]), tuple(ref_state["weights"]))
            for a, b in zip(summary["weights"], ref_state["weights"]):
                self.assertAlmostEqual(a, b, delta=1e-12)
            self.assertAlmostEqual(summary["bias"], ref_state["bias"], delta=1e-12)
            self.assertAlmostEqual(summary["cumulative_eta"], ref_state["cumulative_eta"], delta=1e-12)

            ref_records = {r.batch_id: r for r in ref_coord.audit_report().records}
            for result in recon.batch_results:
                ref = ref_records[result.batch_id]
                self.assertEqual(result.verdict, ref.verdict)
                self.assertAlmostEqual(result.cure_eq, ref.post_cure_eq, delta=1e-10)
                self.assertEqual(result.reduction_digest, ref.reduction_digest)
        finally:
            ref_ledger.close()

    def test_arbitrary_random_splits_all_match_canonical_clean_settlement(self) -> None:
        frozen, _ = self._commit_scenario()
        plan = self.coord.plan_recovery("bad-drift", candidate_ids=frozen)
        recon = plan.reconciliation
        self.assertTrue(recon.parity_passed)

        # Extra adversarial split profiles driven directly through the engine.
        engine = self.coord.reconciler._engine
        policy = self.ledger.active_policy()
        baseline = self.ledger.latest_checkpoint()
        clean = self.coord.reconciler._gather_clean_batches(
            "bad-drift", frozen, spike_filter_enabled=True
        )[0]
        canonical = engine.settle_chain(clean, policy, baseline, micro_size=8, pad_to_multiple=True)
        canonical_by_id = {o.batch_id: o for o in canonical}

        rng = random.Random(20261209)
        for micro in (1, 2, 4, 7, 8, 13):
            shuffled = rng.choice([True, False])
            alt = engine.settle_chain(
                clean, policy, baseline, micro_size=micro, pad_to_multiple=micro % 2 == 0,
                shuffle_seed=100 + micro if shuffled else None,
            )
            for out in alt:
                ref = canonical_by_id[out.batch_id]
                self.assertEqual(out.reduction_digest, ref.reduction_digest, f"micro={micro}")
                self.assertEqual(out.verdict, ref.verdict, f"micro={micro}")
                self.assertLessEqual(
                    max(abs(a - b) for a, b in zip(out.weights, ref.weights)), 1e-9
                )

    # -- spike curation ------------------------------------------------------

    def test_spike_filter_removes_only_abnormal_spikes_deterministically(self) -> None:
        flt = SpikeFilter(z_threshold=4.5)
        samples = [
            CuringProbeSample(f"c{i}", "cav-1", "steam", BASE_TS + i * 50,
                              168.0, 2.0, 42.0, 0.9, 10.5)
            for i in range(6)
        ]
        samples[3] = CuringProbeSample(
            sample_id="c3", cavity_id="cav-1", channel="steam", cycle_ts_ms=BASE_TS + 150,
            steam_temp_c=168.0, nitrogen_mpa=12.0, bladder_flux=42.0, cure_target=0.9,
            duration_s=10.5,
        )
        kept, exclusions = flt.filter(samples, batch_id="b")
        self.assertEqual(len(exclusions), 1)
        self.assertEqual(exclusions[0].sample_id, "c3")
        self.assertEqual(exclusions[0].field, "nitrogen_mpa")
        self.assertGreater(exclusions[0].z_score, 4.5)
        self.assertEqual(len(kept), 5)

        shuffled = list(samples)
        random.Random(7).shuffle(shuffled)
        _, exclusions_shuffled = flt.filter(shuffled, batch_id="b")
        self.assertEqual({e.sample_id for e in exclusions_shuffled}, {"c3"})

        normal = nominal_samples("plain", count=6)
        _, normal_exclusions = flt.filter(normal, batch_id="plain")
        self.assertEqual(normal_exclusions, ())

    def test_recovery_records_spike_exclusions_in_report(self) -> None:
        # A surviving shift carrying a blatant pressure/temp spike.
        self.coord.process_and_commit(
            batch_id="bad-first", press_id="p", samples=nominal_samples("bad-first"),
            window_start_ms=BASE_TS, window_end_ms=WINDOW_END,
        )
        spiked = nominal_samples("spk", count=12)
        spiked[4] = CuringProbeSample(
            sample_id="spk-s04", cavity_id="cav-0", channel="steam", cycle_ts_ms=BASE_TS + 200,
            steam_temp_c=231.0, nitrogen_mpa=2.0, bladder_flux=42.0, cure_target=0.9,
            duration_s=10.5,
        )
        self.coord.process_and_commit(
            batch_id="spiked-shift", press_id="p", samples=spiked,
            window_start_ms=BASE_TS, window_end_ms=WINDOW_END,
        )
        ret = self.coord.retract_batch("bad-first")
        report = self.coord.reconcile_retraction(
            "bad-first", candidate_ids=tuple(ret["frozen_batches"])
        )
        self.assertEqual(report.reconciliation.spike_exclusions[0].batch_id, "spiked-shift")
        self.assertIn("spk-s04", report.reconciliation.batch_results[0].spike_sample_ids)
        self.assertTrue(report.reconciliation.parity_passed)

    # -- 3: warnings update with recomputation -------------------------------

    def test_under_cure_warning_tracks_recomputed_cold_batch(self) -> None:
        frozen, _ = self._commit_scenario()
        self.assertTrue(
            any(w.batch_id == "shift-cold" and w.status == "active" for w in self.coord.warnings)
        )
        report = self.coord.reconcile_retraction("bad-drift", candidate_ids=frozen)
        board = self.coord.warning_board
        cold_warning = board.for_batch("shift-cold")
        self.assertIsNotNone(cold_warning)
        self.assertIn(cold_warning.status, {"active", "updated"})
        self.assertEqual(cold_warning.verdict, "undercure_blocked")
        self.assertTrue(any(b.batch_id == "shift-cold" for b in report.reconciliation.batch_results))
        self.assertIn("shift-cold", report.reconciliation.warnings_active)

    def test_stale_false_under_cure_warning_is_cleared_by_clean_recompute(self) -> None:
        self.coord.process_and_commit(
            batch_id="bad-first", press_id="p", samples=nominal_samples("bad-first"),
            window_start_ms=BASE_TS, window_end_ms=WINDOW_END,
        )
        self.coord.process_and_commit(
            batch_id="normal-shift", press_id="p", samples=nominal_samples("normal-shift"),
            window_start_ms=BASE_TS, window_end_ms=WINDOW_END,
        )
        ret = self.coord.retract_batch("bad-first")
        # Simulate the drift-induced false alarm left on the normal shift board.
        self.coord.warning_board.upsert(
            UnderCureWarning(
                warning_id="warn-normal-shift", batch_id="normal-shift", press_id="p",
                policy_version="vulcan-2026.1", revision=3, severity="block",
                verdict="undercure_blocked", cure_eq=0.71, threshold=0.82,
                status="active", reason="drifted pressure reading", updated_seq=3,
            )
        )
        report = self.coord.reconcile_retraction(
            "bad-first", candidate_ids=tuple(ret["frozen_batches"])
        )
        self.assertIn("normal-shift", report.reconciliation.warnings_cleared)
        self.assertEqual(self.coord.warning_board.for_batch("normal-shift").status, "cleared")

    def test_retracted_batch_warning_is_marked_retracted(self) -> None:
        self.coord.process_and_commit(
            batch_id="false-alarm-batch", press_id="p", samples=cold_samples("fa"),
            window_start_ms=BASE_TS, window_end_ms=WINDOW_END,
        )
        self.assertIsNotNone(self.coord.warning_board.for_batch("false-alarm-batch"))
        self.coord.retract_batch("false-alarm-batch")
        warning = self.coord.warning_board.for_batch("false-alarm-batch")
        self.assertEqual(warning.status, "retracted")
        self.assertTrue(all(w.status != "active" or w.batch_id != "false-alarm-batch"
                             for w in self.coord.warnings))

    # -- 4: idempotent retry -------------------------------------------------

    def test_retry_same_recovery_id_does_not_double_post(self) -> None:
        frozen, survivors = self._commit_scenario()
        first = self.coord.reconcile_retraction("bad-drift", candidate_ids=frozen)
        rid = first.recovery_id
        rev_after_first = self.ledger.current_revision()
        self.assertEqual(rev_after_first, first.revision_after)

        second = self.coord.reconcile_retraction(
            "bad-drift", recovery_id=rid, candidate_ids=frozen
        )
        self.assertEqual(second.status, "deduplicated")
        self.assertTrue(second.idempotent_replay)
        self.assertEqual(self.ledger.current_revision(), rev_after_first)

        third = self.coord.retry_recovery(rid)
        self.assertEqual(third.status, "deduplicated")
        self.assertTrue(third.idempotent_replay)
        self.assertEqual(self.ledger.current_revision(), rev_after_first)

        events = self.ledger.list_audit_events(limit=10_000)
        self.assertEqual(sum(1 for e in events if e["event_type"] == "recovery_applied"), 1)
        self.assertEqual(sum(1 for e in events if e["event_type"] == "batch_recovered"), len(survivors))
        run = self.ledger.get_recovery_run(rid)
        self.assertIsNotNone(run)
        self.assertEqual(run["status"], "applied")
        self.assertEqual(tuple(run["detail"]["applied_batch_ids"]), tuple(survivors))

    def test_same_recovery_id_different_digest_is_rejected(self) -> None:
        frozen, _ = self._commit_scenario()
        plan = self.coord.plan_recovery("bad-drift", recovery_id="fixed-rid", candidate_ids=frozen)
        self.coord.execute_recovery(plan)
        # Rebuild a plan under the same id but a changed scope fingerprint.
        tight = RecoveryBudget(max_batches=1)
        changed = self.coord.plan_recovery(
            "bad-drift", recovery_id="fixed-rid", candidate_ids=frozen, budget=tight
        )
        with self.assertRaises(OptimisticLockError):
            self.coord.execute_recovery(changed)

    # -- 5: version fence ----------------------------------------------------

    def test_policy_version_change_fences_stale_recovery_plan(self) -> None:
        frozen, _ = self._commit_scenario()
        plan = self.coord.plan_recovery("bad-drift", candidate_ids=frozen)
        stale_rev = plan.fence_revision
        self.assertEqual(self.ledger.current_revision(), stale_rev)

        self.coord.publish_policy(PolicySnapshot("vulcan-2026.2", revision=1, undercure_min_eq=0.80))
        self.coord.process_and_commit(
            batch_id="v2-new-shift", press_id="press-A1",
            samples=nominal_samples("v2", temp=170.0),
            window_start_ms=BASE_TS, window_end_ms=WINDOW_END,
            policy_version="vulcan-2026.2",
        )
        self.assertGreater(self.ledger.current_revision(), stale_rev)

        with self.assertRaises(RecoveryVersionFenceError):
            self.coord.execute_recovery(plan)

        # Old accounts were not overwritten; the suffix stays frozen.
        for bid in frozen:
            self.assertEqual(self.ledger.get_batch(bid).status, "frozen")
        self.assertEqual(self.ledger.active_policy().policy_version, "vulcan-2026.2")
        events = self.ledger.list_audit_events(limit=10_000)
        self.assertFalse(any(e["event_type"] == "recovery_applied" for e in events))
        self.assertIsNone(self.ledger.get_recovery_run(plan.recovery_id))

    def test_stale_expected_revision_http_returns_conflict(self) -> None:
        app = VulcanServiceApp(":memory:")
        try:
            app.dispatch("POST", "/api/v1/vulcan/batches", _http_payload("http-bad"))
            app.dispatch("POST", "/api/v1/vulcan/batches", _http_payload("http-s1"))
            ret_code, ret_body = app.dispatch(
                "POST", "/api/v1/vulcan/policies/rollback",
                {"retract_batch_id": "http-bad"},
            )
            self.assertEqual(ret_code, 200)
            stale_rev = ret_body["revision"]  # revision right after retraction
            app.dispatch(
                "POST", "/api/v1/vulcan/policies/rollback",
                {"action": "publish", "policy": {"policy_version": "vulcan-2026.2"}},
            )
            code, body = app.dispatch(
                "POST", "/api/v1/vulcan/recovery/reconcile",
                {
                    "retract_batch_id": "http-bad",
                    "expected_revision": stale_rev,
                    "candidate_ids": ["http-s1"],
                },
            )
            self.assertEqual(code, 409)
            self.assertIn(body["error"], {"version_fence", "conflict"})
            self.assertEqual(app.ledger.get_batch("http-s1").status, "frozen")
            events = app.ledger.list_audit_events(limit=10_000)
            self.assertFalse(any(e["event_type"] == "recovery_applied" for e in events))
        finally:
            app.close()

    # -- 6: budget-adjudicated scope ----------------------------------------

    def test_tight_batch_budget_selects_prefix_and_reports_metrics(self) -> None:
        self.coord.process_and_commit(
            batch_id="bad0", press_id="p", samples=nominal_samples("bad0"),
            window_start_ms=BASE_TS, window_end_ms=WINDOW_END,
        )
        ids = [f"shift-{i:02d}" for i in range(6)]
        for i, bid in enumerate(ids):
            self.coord.process_and_commit(
                batch_id=bid, press_id="p", samples=nominal_samples(bid, temp=168.0 + i),
                window_start_ms=BASE_TS, window_end_ms=WINDOW_END,
            )
        ret = self.coord.retract_batch("bad0")
        budget = RecoveryBudget(max_batches=2, max_elapsed_ms=30_000.0, max_peak_memory_kib=262_144.0)
        plan = self.coord.plan_recovery("bad0", candidate_ids=tuple(ret["frozen_batches"]), budget=budget)
        scope = plan.scope
        self.assertEqual(scope.mode, "budgeted_partial")
        self.assertEqual(scope.selected_batch_ids, ("shift-00", "shift-01"))
        self.assertEqual(len(scope.deferred_batch_ids), 4)
        self.assertTrue(plan.reconciliation.parity_passed)  # full screen still reconciled

        report = self.coord.execute_recovery(plan)
        self.assertEqual(report.status, "applied")
        self.assertEqual(report.applied_batch_ids, ("shift-00", "shift-01"))
        self.assertTrue(report.within_budget, report.budget_violations)
        self.assertGreater(report.elapsed_ms, 0.0)
        self.assertGreater(report.peak_memory_kib, 0.0)
        self.assertEqual(self.ledger.get_batch("shift-00").status, "committed")
        self.assertEqual(self.ledger.get_batch("shift-05").status, "frozen")

        # A follow-up full recovery releases the deferred tranche.
        full = self.coord.reconcile_retraction("bad0", candidate_ids=tuple(ret["frozen_batches"]))
        self.assertEqual(len(full.applied_batch_ids), 6)
        self.assertTrue(full.reconciliation.parity_passed)
        self.assertEqual(self.coord.audit_report().frozen_count, 0)

    def test_safety_rule_always_includes_high_risk_under_cure_batch(self) -> None:
        self.coord.process_and_commit(
            batch_id="bad0", press_id="p", samples=nominal_samples("bad0"),
            window_start_ms=BASE_TS, window_end_ms=WINDOW_END,
        )
        ids = [f"shift-{i:02d}" for i in range(6)]
        for i, bid in enumerate(ids):
            samples = cold_samples(bid, count=8) if i == 4 else nominal_samples(bid)
            self.coord.process_and_commit(
                batch_id=bid, press_id="p", samples=samples,
                window_start_ms=BASE_TS, window_end_ms=WINDOW_END,
            )
        ret = self.coord.retract_batch("bad0")
        budget = RecoveryBudget(max_batches=2)
        plan = self.coord.plan_recovery("bad0", candidate_ids=tuple(ret["frozen_batches"]), budget=budget)
        self.assertEqual(plan.scope.mode, "safety_first_partial")
        self.assertIn("shift-04", plan.scope.selected_batch_ids)
        self.assertNotIn("shift-05", plan.scope.selected_batch_ids)
        self.assertEqual(plan.scope.deferred_batch_ids, ("shift-05",))
        self.assertGreaterEqual(plan.scope.safety_cut_length, 5)
        report = self.coord.execute_recovery(plan)
        self.assertIn("shift-04", report.applied_batch_ids)
        self.assertEqual(report.deferred_batch_ids, ("shift-05",))
        cold_warning = self.coord.warning_board.for_batch("shift-04")
        self.assertIn(cold_warning.status, {"active", "updated"})
        self.assertEqual(self.ledger.get_batch("shift-04").status, "committed")
        self.assertEqual(self.ledger.get_batch("shift-05").status, "frozen")

    def test_default_budget_covers_typical_shift_recovery(self) -> None:
        frozen, _ = self._commit_scenario()
        report = self.coord.reconcile_retraction("bad-drift", candidate_ids=frozen)
        self.assertEqual(report.scope.mode, "full")
        self.assertTrue(report.within_budget)
        self.assertEqual(report.budget_violations, ())

    # -- entry flag, HTTP, CLI, aliases, persistence ------------------------

    def test_retract_entry_with_reconcile_flag_returns_recovery_report(self) -> None:
        self.coord.process_and_commit(
            batch_id="bad", press_id="p", samples=nominal_samples("bad"),
            window_start_ms=BASE_TS, window_end_ms=WINDOW_END,
        )
        self.coord.process_and_commit(
            batch_id="ok-1", press_id="p", samples=nominal_samples("ok-1"),
            window_start_ms=BASE_TS, window_end_ms=WINDOW_END,
        )
        res = self.coord.retract_batch("bad", reconcile=True)
        self.assertIn("recovery", res)
        recovery = res["recovery"]
        self.assertEqual(recovery["status"], "applied")
        self.assertTrue(recovery["reconciliation"]["parity_passed"])
        self.assertIn("ok-1", recovery["applied_batch_ids"])
        self.assertEqual(self.coord.audit_report().frozen_count, 0)

    def test_http_recovery_endpoints_warnings_and_route_catalog(self) -> None:
        app = VulcanServiceApp(":memory:")
        try:
            self.assertEqual(app.dispatch("POST", "/api/v1/vulcan/batches", _http_payload("h-bad"))[0], 200)
            self.assertEqual(app.dispatch("POST", "/api/v1/vulcan/batches", _http_payload("h-s1"))[0], 200)
            self.assertEqual(
                app.dispatch("POST", "/api/v1/vulcan/batches", _http_payload("h-cold", temp=142.0))[0], 200
            )

            code, body = app.dispatch(
                "POST", "/api/v1/vulcan/policies/rollback",
                {"retract_batch_id": "h-bad", "reconcile": True},
            )
            self.assertEqual(code, 200)
            self.assertEqual(body["recovery"]["status"], "applied")
            self.assertTrue(body["recovery"]["reconciliation"]["parity_passed"])
            self.assertIn("h-cold", body["recovery"]["applied_batch_ids"])

            code, warnings_body = app.dispatch("GET", "/api/v1/vulcan/warnings")
            self.assertEqual(code, 200)
            self.assertTrue(any(w["batch_id"] == "h-cold" for w in warnings_body["warnings"]))

            code, audit = app.dispatch("GET", "/api/v1/vulcan/audit")
            self.assertEqual(code, 200)
            self.assertEqual(audit["frozen_count"], 0)

            code, routes = app.dispatch("GET", "/routes")
            self.assertEqual(code, 200)
            paths = {r["path"] for r in routes["routes"]}
            self.assertIn("/api/v1/vulcan/recovery/reconcile", paths)
            self.assertIn("/api/v1/vulcan/recovery/plan", paths)
            self.assertIn("/api/v1/vulcan/warnings", paths)

            # Dedicated reconcile endpoint retries the same recovery idempotently.
            first_rid = body["recovery"]["recovery_id"]
            code, body = app.dispatch(
                "POST", "/api/v1/vulcan/recovery/reconcile",
                {"retract_batch_id": "h-bad", "recovery_id": first_rid},
            )
            self.assertEqual(code, 200, body)
            self.assertEqual(body["status"], "deduplicated")

            code, plan_body = app.dispatch(
                "POST", "/api/v1/vulcan/recovery/plan",
                {"retract_batch_id": "h-bad", "candidate_ids": ["h-s1"]},
            )
            self.assertEqual(code, 200, plan_body)
            self.assertIn("scope", plan_body)
            self.assertIn("reconciliation", plan_body)
        finally:
            app.close()

    def test_cli_recovery_demo_and_fault_replay_case(self) -> None:
        demo = run_recovery_demo(":memory:")
        self.assertTrue(demo["recovery"]["reconciliation"]["parity_passed"])
        self.assertTrue(demo["recovery"]["within_budget"])
        self.assertEqual(demo["retry"]["status"], "deduplicated")
        self.assertEqual(demo["audit_summary"]["frozen_count"], 0)
        self.assertEqual(cli_main(["recovery-demo"]), 0)

        replay = run_fault_replay()
        self.assertTrue(replay["all_passed"])
        self.assertIn("retraction_reconcile", [c["case_name"] for c in replay["cases"]])
        self.assertEqual(cli_main(["fuzz"]), 0)

    def test_alias_imports_resolve_to_same_implementation(self) -> None:
        from bladder_cure_grad.cure_audit_trail import RetractionReconciler as AuditAlias
        from bladder_cure_grad import RetractionReconciler as TopAlias
        self.assertIs(AuditAlias, RetractionReconciler)
        self.assertIs(TopAlias, RetractionReconciler)
        self.assertIs(AliasReconciler, RetractionReconciler)
        self.assertIs(ModuleAliasReconciler, RecoveryReconciler)
        self.assertIs(RecoveryReconciler, RetractionReconciler)

        from bladder_cure_grad.retract_reconcile.service import RetractionReconciler as RetractPkg
        from bladder_cure_grad.recovery_reconcile.service import RetractionReconciler as RecoveryPkg
        from bladder_cure_grad.cure_audit_trail.recovery import RetractionReconciler as AuditSub
        from bladder_cure_grad.cure_audit_trail.reconcile import ReconciliationEngine
        self.assertIs(RetractPkg, RetractionReconciler)
        self.assertIs(RecoveryPkg, RetractionReconciler)
        self.assertIs(AuditSub, RetractionReconciler)
        self.assertIs(ReconciliationEngine, RetractionReconciler)

        from bladder_cure_grad.retraction_reconcile import (
            CureWarning, RecoveryLimits, RecoveryResult, RecoveryScope, ReconciliationResult,
            SpikeDetector, RecoveryCoordinator, run_retraction_reconciliation,
        )
        from bladder_cure_grad.retraction_reconcile.contracts import RecoveryReport, ReconciliationReport
        from bladder_cure_grad.retraction_reconcile.contracts import RecoveryBudget, RecoveryScopeDecision
        from bladder_cure_grad.retraction_reconcile.contracts import UnderCureWarning
        from bladder_cure_grad.retraction_reconcile.service import SpikeFilter
        self.assertIs(RecoveryResult, RecoveryReport)
        self.assertIs(ReconciliationResult, ReconciliationReport)
        self.assertIs(RecoveryScope, RecoveryScopeDecision)
        self.assertIs(RecoveryLimits, RecoveryBudget)
        self.assertIs(CureWarning, UnderCureWarning)
        self.assertIs(SpikeDetector, SpikeFilter)
        self.assertIs(RecoveryCoordinator, RetractionReconciler)
        self.assertTrue(callable(run_retraction_reconciliation))

    def test_file_backed_sources_survive_reopen_for_recompute(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = str(Path(tmp) / "recovery.sqlite3")
            ledger1 = VulcanLedgerStore(db_file)
            coord1 = CureAuditCoordinator(ledger1)
            coord1.process_and_commit(
                batch_id="persist-bad", press_id="p", samples=nominal_samples("persist-bad"),
                window_start_ms=BASE_TS, window_end_ms=WINDOW_END,
            )
            coord1.process_and_commit(
                batch_id="persist-ok", press_id="p", samples=nominal_samples("persist-ok"),
                window_start_ms=BASE_TS, window_end_ms=WINDOW_END,
            )
            ret = coord1.retract_batch("persist-bad")
            frozen = tuple(ret["frozen_batches"])
            ledger1.close()

            ledger2 = VulcanLedgerStore(db_file)
            coord2 = CureAuditCoordinator(ledger2)
            try:
                self.assertIsNotNone(coord2.source_registry.get("persist-ok"))
                report = coord2.reconcile_retraction("persist-bad", candidate_ids=frozen)
                self.assertTrue(report.reconciliation.parity_passed)
                self.assertEqual(report.applied_batch_ids, frozen)
                self.assertEqual(coord2.audit_report().frozen_count, 0)
            finally:
                ledger2.close()


def _http_payload(batch_id: str, temp: float = 168.0) -> dict:
    return {
        "batch_id": batch_id,
        "press_id": "press-01",
        "window_start_ms": BASE_TS,
        "window_end_ms": WINDOW_END,
        "samples": [
            {
                "sample_id": f"{batch_id}-s-{i}",
                "cavity_id": f"cav-{i % 4}",
                "channel": "steam",
                "cycle_ts_ms": BASE_TS + i * 50,
                "steam_temp_c": temp if temp < 200 else temp,
                "nitrogen_mpa": 1.5 if temp < 150 else 2.0,
                "bladder_flux": 25.0 if temp < 150 else 42.0,
                "cure_target": 0.9,
                "duration_s": 8.0 if temp < 150 else 10.5,
            }
            for i in range(8)
        ],
    }


if __name__ == "__main__":
    unittest.main()
