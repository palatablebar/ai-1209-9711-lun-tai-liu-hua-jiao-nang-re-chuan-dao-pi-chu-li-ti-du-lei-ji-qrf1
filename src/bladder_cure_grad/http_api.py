"""Standard-library ThreadingHTTPServer API for bladder_cure_grad."""

from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from typing import Any
from urllib.parse import urlparse

from .cure_audit_trail.service import CureAuditCoordinator
from .press_cycle_in.service import PressCycleIngestor
from .retraction_reconcile.contracts import RecoveryBudget, RecoveryVersionFenceError
from .vulcan_ledger_wal.contracts import FrozenPolicyError, OptimisticLockError, PolicySnapshot
from .vulcan_ledger_wal.service import VulcanLedgerStore

REGISTERED_ROUTES = (
    {"method": "GET", "path": "/healthz", "summary": "Service and ledger liveness"},
    {"method": "GET", "path": "/routes", "summary": "Registered HTTP API catalog"},
    {"method": "GET", "path": "/api/v1/vulcan/state", "summary": "Active policy and checkpoint state"},
    {"method": "POST", "path": "/api/v1/vulcan/batches", "summary": "Ingest and commit curing press batch"},
    {"method": "POST", "path": "/api/v1/vulcan/policies/rollback", "summary": "Rollback policy or retract batch"},
    {"method": "GET", "path": "/api/v1/vulcan/audit", "summary": "Reconciliation records and WAL audit trail"},
    {"method": "GET", "path": "/api/v1/vulcan/warnings", "summary": "Under-cure warnings updated by recomputation"},
    {"method": "POST", "path": "/api/v1/vulcan/recovery/reconcile", "summary": "Retraction-entry recompute reconciliation and scoped recovery"},
    {"method": "POST", "path": "/api/v1/vulcan/recovery/plan", "summary": "Plan budget-adjudicated recovery without ledger writes"},
)


class VulcanServiceApp:
    """In-process HTTP dispatcher wrapping the WAL ledger and audit coordinator."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._ledger = VulcanLedgerStore(db_path=db_path)
        self._coordinator = CureAuditCoordinator(self._ledger)

    @property
    def ledger(self) -> VulcanLedgerStore:
        return self._ledger

    @property
    def coordinator(self) -> CureAuditCoordinator:
        return self._coordinator

    def close(self) -> None:
        self._ledger.close()

    def dispatch(self, method: str, path: str, payload: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
        """Route a parsed HTTP request to the matching handler and return (status, json_dict)."""
        clean_path = urlparse(path).path
        verb = method.upper()
        body = payload if isinstance(payload, dict) else {}

        if verb == "GET" and clean_path == "/healthz":
            state = self._ledger.get_state_summary()
            return HTTPStatus.OK, {
                "status": "ok",
                "service": "bladder_cure_grad",
                "policy_version": state["policy_version"],
                "revision": state["revision"],
            }

        if verb == "GET" and clean_path == "/routes":
            return HTTPStatus.OK, {"routes": list(REGISTERED_ROUTES)}

        if verb == "GET" and clean_path == "/api/v1/vulcan/state":
            return HTTPStatus.OK, self._ledger.get_state_summary()

        if verb == "GET" and clean_path == "/api/v1/vulcan/audit":
            report = self._coordinator.audit_report()
            return HTTPStatus.OK, {
                "state_summary": report.state_summary,
                "frozen_count": report.frozen_count,
                "retracted_count": report.retracted_count,
                "records": [asdict(r) for r in report.records],
                "events": list(report.events),
                "warnings": [asdict(w) for w in report.warnings],
            }

        if verb == "GET" and clean_path == "/api/v1/vulcan/warnings":
            return HTTPStatus.OK, {"warnings": [asdict(w) for w in self._coordinator.warnings]}

        if verb == "POST" and clean_path == "/api/v1/vulcan/batches":
            return self._handle_post_batch(body)

        if verb == "POST" and clean_path == "/api/v1/vulcan/policies/rollback":
            return self._handle_rollback(body)

        if verb == "POST" and clean_path == "/api/v1/vulcan/recovery/reconcile":
            return self._handle_recovery_reconcile(body)

        if verb == "POST" and clean_path == "/api/v1/vulcan/recovery/plan":
            return self._handle_recovery_plan(body)

        return HTTPStatus.NOT_FOUND, {"error": "not_found", "path": clean_path, "method": verb}

    def _handle_post_batch(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        try:
            batch_id = str(body["batch_id"])
            press_id = str(body.get("press_id") or "press-01")
            window_start_ms = int(body["window_start_ms"])
            window_end_ms = int(body["window_end_ms"])
            raw_samples = body.get("samples")
            if not isinstance(raw_samples, list):
                raise ValueError("samples must be a JSON list")
            samples = PressCycleIngestor.build_sample_dicts(raw_samples)
            exp_rev = body.get("expected_revision")
            rec = self._coordinator.process_and_commit(
                batch_id=batch_id,
                press_id=press_id,
                samples=samples,
                window_start_ms=window_start_ms,
                window_end_ms=window_end_ms,
                expected_revision=int(exp_rev) if exp_rev is not None else None,
                policy_version=body.get("policy_version"),
                micro_batch_size=int(body["micro_batch_size"]) if body.get("micro_batch_size") is not None else None,
            )
            return HTTPStatus.OK, asdict(rec)
        except (OptimisticLockError, FrozenPolicyError) as err:
            return HTTPStatus.CONFLICT, {"error": "conflict", "detail": str(err)}
        except (KeyError, TypeError, ValueError) as err:
            return HTTPStatus.BAD_REQUEST, {"error": "bad_request", "detail": str(err)}

    def _handle_rollback(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        try:
            exp_rev = body.get("expected_revision")
            rev_val = int(exp_rev) if exp_rev is not None else None
            reason = str(body.get("reason") or "api_request")

            if body.get("action") == "publish":
                pol_data = body.get("policy") or {}
                snap = PolicySnapshot(
                    policy_version=str(pol_data["policy_version"]),
                    revision=rev_val or self._ledger.current_revision(),
                    temp_scale=float(pol_data.get("temp_scale", 1.0)),
                    pressure_scale=float(pol_data.get("pressure_scale", 1.0)),
                    flux_scale=float(pol_data.get("flux_scale", 1.0)),
                    undercure_min_eq=float(pol_data.get("undercure_min_eq", 0.82)),
                )
                activated = self._coordinator.publish_policy(snap, expected_revision=rev_val)
                return HTTPStatus.OK, asdict(activated)

            if body.get("retract_batch_id"):
                budget = _budget_from_body(body)
                reconcile = bool(body.get("reconcile") or body.get("auto_reconcile") or body.get("recompute"))
                res = self._coordinator.retract_batch(
                    batch_id=str(body["retract_batch_id"]),
                    expected_revision=rev_val,
                    reason=reason,
                    reconcile=reconcile,
                    recovery_id=body.get("recovery_id"),
                    recovery_budget=budget,
                    spike_filter_enabled=bool(body.get("spike_filter", True)),
                )
                return HTTPStatus.OK, res

            target_version = str(body["target_version"])
            res = self._coordinator.rollback_policy(
                target_version=target_version,
                expected_revision=rev_val,
                reason=reason,
            )
            return HTTPStatus.OK, res
        except (OptimisticLockError, FrozenPolicyError) as err:
            return HTTPStatus.CONFLICT, {"error": "conflict", "detail": str(err)}
        except (KeyError, TypeError, ValueError) as err:
            return HTTPStatus.BAD_REQUEST, {"error": "bad_request", "detail": str(err)}

    def _handle_recovery_reconcile(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        try:
            batch_id = str(body.get("retract_batch_id") or body.get("batch_id") or "")
            if not batch_id:
                raise ValueError("retract_batch_id (or batch_id) is required")
            budget = _budget_from_body(body)
            exp_rev = body.get("expected_revision")
            candidate_ids = body.get("candidate_ids")
            report = self._coordinator.reconcile_retraction(
                batch_id,
                recovery_id=body.get("recovery_id"),
                budget=budget,
                expected_revision=int(exp_rev) if exp_rev is not None else None,
                candidate_ids=list(candidate_ids) if isinstance(candidate_ids, list) else None,
                spike_filter_enabled=bool(body.get("spike_filter", True)),
                apply=bool(body.get("apply", True)),
            )
            return HTTPStatus.OK, asdict(report)
        except RecoveryVersionFenceError as err:
            return HTTPStatus.CONFLICT, {"error": "version_fence", "detail": str(err)}
        except (OptimisticLockError, FrozenPolicyError) as err:
            return HTTPStatus.CONFLICT, {"error": "conflict", "detail": str(err)}
        except (KeyError, TypeError, ValueError) as err:
            return HTTPStatus.BAD_REQUEST, {"error": "bad_request", "detail": str(err)}

    def _handle_recovery_plan(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        try:
            batch_id = str(body.get("retract_batch_id") or body.get("batch_id") or "")
            if not batch_id:
                raise ValueError("retract_batch_id (or batch_id) is required")
            budget = _budget_from_body(body)
            exp_rev = body.get("expected_revision")
            candidate_ids = body.get("candidate_ids")
            plan = self._coordinator.plan_recovery(
                batch_id,
                recovery_id=body.get("recovery_id"),
                budget=budget,
                expected_revision=int(exp_rev) if exp_rev is not None else None,
                candidate_ids=list(candidate_ids) if isinstance(candidate_ids, list) else None,
                spike_filter_enabled=bool(body.get("spike_filter", True)),
            )
            return HTTPStatus.OK, asdict(plan)
        except RecoveryVersionFenceError as err:
            return HTTPStatus.CONFLICT, {"error": "version_fence", "detail": str(err)}
        except (OptimisticLockError, FrozenPolicyError) as err:
            return HTTPStatus.CONFLICT, {"error": "conflict", "detail": str(err)}
        except (KeyError, TypeError, ValueError) as err:
            return HTTPStatus.BAD_REQUEST, {"error": "bad_request", "detail": str(err)}


def _budget_from_body(body: dict[str, Any]) -> RecoveryBudget | None:
    """Build a RecoveryBudget from either ``budget`` or top-level limit keys."""
    raw = body.get("recovery_budget") or body.get("budget")
    if not isinstance(raw, dict):
        raw = {
            key: body[key]
            for key in (
                "max_elapsed_ms", "max_peak_memory_kib", "max_batches",
                "max_samples", "spike_z_threshold", "spike_min_group_size",
            )
            if key in body
        }
    if not raw:
        return None
    allowed = {field for field in RecoveryBudget.__dataclass_fields__}
    return RecoveryBudget(**{k: v for k, v in raw.items() if k in allowed})


def create_http_server(host: str = "0.0.0.0", port: int = 8000, db_path: str | None = None) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer bound to VulcanServiceApp."""
    resolved_db = db_path or os.environ.get("BLADDER_DB_PATH") or ":memory:"
    app = VulcanServiceApp(db_path=resolved_db)

    class VulcanRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:
            return

        def _send_json(self, status: int, body: dict[str, Any]) -> None:
            encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:
            status, body = app.dispatch("GET", self.path)
            self._send_json(status, body)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or "0")
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                parsed = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as err:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_json", "detail": str(err)})
                return
            status, body = app.dispatch("POST", self.path, parsed)
            self._send_json(status, body)

    server = ThreadingHTTPServer((host, port), VulcanRequestHandler)
    setattr(server, "vulcan_app", app)
    return server
