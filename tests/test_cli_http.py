import json
import threading
import unittest
import urllib.request

from bladder_cure_grad.cli import main as cli_main, run_bench, run_demo, run_fault_replay
from bladder_cure_grad.http_api import VulcanServiceApp, create_http_server


class TestCliHttp(unittest.TestCase):
    def setUp(self) -> None:
        self.app = VulcanServiceApp(":memory:")
        self.base_ts = 1_700_000_000_000

    def tearDown(self) -> None:
        self.app.close()

    def _sample_payload(self, batch_id: str = "http-b1", temp: float = 168.0) -> dict:
        return {
            "batch_id": batch_id,
            "press_id": "press-01",
            "window_start_ms": self.base_ts,
            "window_end_ms": self.base_ts + 5000,
            "samples": [
                {
                    "sample_id": f"s-{i}",
                    "cavity_id": f"cav-{i % 4}",
                    "channel": "steam",
                    "cycle_ts_ms": self.base_ts + i * 50,
                    "steam_temp_c": temp,
                    "nitrogen_mpa": 2.0,
                    "bladder_flux": 42.0,
                    "cure_target": 0.9,
                    "duration_s": 10.5,
                }
                for i in range(8)
            ],
        }

    def test_healthz_and_routes_dispatch(self) -> None:
        s1, h = self.app.dispatch("GET", "/healthz")
        s2, r = self.app.dispatch("GET", "/routes")
        s3, nf = self.app.dispatch("GET", "/nonexistent")
        self.assertEqual(s1, 200)
        self.assertEqual(h["status"], "ok")
        self.assertEqual(s2, 200)
        self.assertGreaterEqual(len(r["routes"]), 6)
        self.assertEqual(s3, 404)
        self.assertEqual(nf["error"], "not_found")

    def test_state_and_batch_post_dispatch(self) -> None:
        st_code, state = self.app.dispatch("GET", "/api/v1/vulcan/state")
        self.assertEqual(st_code, 200)
        self.assertEqual(state["policy_version"], "vulcan-2026.1")
        code, body = self.app.dispatch("POST", "/api/v1/vulcan/batches", self._sample_payload())
        self.assertEqual(code, 200)
        self.assertTrue(body["accepted"])
        self.assertEqual(body["commit_status"], "committed")

    def test_policy_publish_rollback_and_audit_dispatch(self) -> None:
        pub_code, _ = self.app.dispatch(
            "POST",
            "/api/v1/vulcan/policies/rollback",
            {"action": "publish", "policy": {"policy_version": "vulcan-2026.2"}},
        )
        self.assertEqual(pub_code, 200)
        self.app.dispatch("POST", "/api/v1/vulcan/batches", self._sample_payload("http-v2"))
        rb_code, rb_body = self.app.dispatch(
            "POST",
            "/api/v1/vulcan/policies/rollback",
            {"target_version": "vulcan-2026.1"},
        )
        self.assertEqual(rb_code, 200)
        self.assertIn("http-v2", rb_body["frozen_batches"])
        aud_code, aud_body = self.app.dispatch("GET", "/api/v1/vulcan/audit")
        self.assertEqual(aud_code, 200)
        self.assertEqual(aud_body["frozen_count"], 1)

    def test_conflict_and_bad_request_status_codes(self) -> None:
        bad_code, _ = self.app.dispatch("POST", "/api/v1/vulcan/batches", {"batch_id": "x"})
        self.assertEqual(bad_code, 400)
        payload = self._sample_payload("conflict-b")
        payload["expected_revision"] = 99
        c_code, _ = self.app.dispatch("POST", "/api/v1/vulcan/batches", payload)
        self.assertEqual(c_code, 409)

    def test_cli_demo_bench_and_fault_replay_runners(self) -> None:
        demo_out = run_demo(":memory:")
        self.assertTrue(demo_out["five_way_parity_passed"])
        self.assertEqual(demo_out["undercure_gate"]["verdict"], "undercure_blocked")
        bench_out = run_bench(items=120, batch_size=24)
        self.assertTrue(bench_out["parity_ok"])
        fuzz_out = run_fault_replay()
        self.assertTrue(fuzz_out["all_passed"])
        self.assertEqual(cli_main(["fuzz"]), 0)

    def test_ephemeral_port_http_smoke(self) -> None:
        server = create_http_server(host="127.0.0.1", port=0, db_path=":memory:")
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.server_address[1]
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["service"], "bladder_cure_grad")
        finally:
            server.shutdown()
            getattr(server, "vulcan_app").close()
            server.server_close()
            thread.join(timeout=1)

    def test_batch_retraction_via_http_rollback_endpoint(self) -> None:
        self.app.dispatch("POST", "/api/v1/vulcan/batches", self._sample_payload("ret-1"))
        self.app.dispatch("POST", "/api/v1/vulcan/batches", self._sample_payload("ret-2", temp=170.0))
        code, body = self.app.dispatch(
            "POST",
            "/api/v1/vulcan/policies/rollback",
            {"retract_batch_id": "ret-1", "reason": "sensor_calibration_error"},
        )
        self.assertEqual(code, 200)
        self.assertEqual(body["frozen_batches"], ["ret-2"])


if __name__ == "__main__":
    unittest.main()
