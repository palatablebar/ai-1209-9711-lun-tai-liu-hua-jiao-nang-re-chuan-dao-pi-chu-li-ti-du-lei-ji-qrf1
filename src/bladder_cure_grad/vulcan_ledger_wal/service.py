"""SQLite WAL curing policy ledger, optimistic-lock commit, and rollback store."""

from dataclasses import asdict
import json
from pathlib import Path
import sqlite3
import threading

from .contracts import (
    BatchCommitRecord,
    CheckpointState,
    CommitReceipt,
    FrozenPolicyError,
    OptimisticLockError,
    PolicySnapshot,
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS ledger_meta (meta_key TEXT PRIMARY KEY, meta_value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS policy_versions (
    policy_version TEXT PRIMARY KEY, revision INTEGER NOT NULL, params_json TEXT NOT NULL,
    active INTEGER NOT NULL, frozen INTEGER NOT NULL, created_seq INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS checkpoints (
    checkpoint_id TEXT PRIMARY KEY, policy_version TEXT NOT NULL, revision INTEGER NOT NULL,
    step_index INTEGER NOT NULL, weights_json TEXT NOT NULL, bias REAL NOT NULL,
    cumulative_eta REAL NOT NULL, frozen INTEGER NOT NULL, created_seq INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS batch_commits (
    batch_id TEXT PRIMARY KEY, press_id TEXT NOT NULL, policy_version TEXT NOT NULL,
    revision INTEGER NOT NULL, checkpoint_id TEXT NOT NULL, payload_digest TEXT NOT NULL,
    status TEXT NOT NULL, verdict TEXT NOT NULL, cure_eq REAL NOT NULL, created_seq INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS audit_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT, event_type TEXT NOT NULL, ref_id TEXT NOT NULL,
    policy_version TEXT NOT NULL, revision INTEGER NOT NULL, detail_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS batch_sources (
    batch_id TEXT PRIMARY KEY, press_id TEXT NOT NULL, policy_version TEXT NOT NULL,
    window_start_ms INTEGER NOT NULL, window_end_ms INTEGER NOT NULL, micro_batch_size INTEGER,
    payload_json TEXT NOT NULL, source_digest TEXT NOT NULL, created_seq INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS recovery_runs (
    recovery_id TEXT PRIMARY KEY, retracted_batch_id TEXT NOT NULL, policy_version TEXT NOT NULL,
    base_revision INTEGER NOT NULL, request_digest TEXT NOT NULL, status TEXT NOT NULL,
    detail_json TEXT NOT NULL, created_seq INTEGER NOT NULL
);
"""


class VulcanLedgerStore:
    """Transactional SQLite WAL store for curing policy versions and checkpoints."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _init_schema(self) -> None:
        with self._lock:
            if self._db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL;")
                self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA busy_timeout=5000;")
            self._conn.executescript(_SCHEMA_SQL)
            cur = self._conn.execute("SELECT meta_value FROM ledger_meta WHERE meta_key = 'current_revision'").fetchone()
            if cur is None:
                default_pol = PolicySnapshot(policy_version="vulcan-2026.1", revision=1)
                self._conn.execute("BEGIN IMMEDIATE")
                try:
                    self._conn.execute("INSERT INTO ledger_meta VALUES ('current_revision', '1')")
                    self._conn.execute("INSERT INTO ledger_meta VALUES ('seq_counter', '1')")
                    self._insert_policy_row(default_pol, active=1, seq=1)
                    self._insert_checkpoint_row("ckpt-0000", default_pol.policy_version, 1, 0, (0.15, 0.10, 0.08), 0.0, 0.0, 1)
                    self._conn.execute("COMMIT")
                except Exception:
                    self._conn.execute("ROLLBACK")
                    raise

    def _next_seq(self) -> int:
        row = self._conn.execute("SELECT meta_value FROM ledger_meta WHERE meta_key = 'seq_counter'").fetchone()
        nxt = int(row["meta_value"]) + 1
        self._conn.execute("UPDATE ledger_meta SET meta_value = ? WHERE meta_key = 'seq_counter'", (str(nxt),))
        return nxt

    def _get_rev(self) -> int:
        row = self._conn.execute("SELECT meta_value FROM ledger_meta WHERE meta_key = 'current_revision'").fetchone()
        return int(row["meta_value"])

    def _set_rev(self, revision: int) -> None:
        self._conn.execute("UPDATE ledger_meta SET meta_value = ? WHERE meta_key = 'current_revision'", (str(revision),))

    def _check_rev(self, expected_revision: int) -> int:
        cur = self._get_rev()
        if cur != expected_revision:
            raise OptimisticLockError(f"expected revision {expected_revision}, active revision is {cur}")
        return cur

    def _insert_policy_row(self, policy: PolicySnapshot, active: int, seq: int) -> None:
        params = asdict(policy)
        for k in ("policy_version", "revision", "frozen"):
            params.pop(k, None)
        self._conn.execute(
            "INSERT INTO policy_versions VALUES (?, ?, ?, ?, ?, ?)",
            (policy.policy_version, policy.revision, json.dumps(params, sort_keys=True), active, int(policy.frozen), seq),
        )

    def _insert_checkpoint_row(
        self, ckpt_id: str, policy_version: str, revision: int, step_index: int,
        weights: tuple[float, float, float], bias: float, cumulative_eta: float, seq: int,
    ) -> None:
        self._conn.execute(
            "INSERT INTO checkpoints VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?)",
            (ckpt_id, policy_version, revision, step_index, json.dumps([float(x) for x in weights]), float(bias), float(cumulative_eta), seq),
        )

    def _row_to_policy(self, row: sqlite3.Row) -> PolicySnapshot:
        return PolicySnapshot(policy_version=row["policy_version"], revision=int(row["revision"]), frozen=bool(row["frozen"]), **json.loads(row["params_json"]))

    def _row_to_checkpoint(self, row: sqlite3.Row) -> CheckpointState:
        w = json.loads(row["weights_json"])
        return CheckpointState(
            checkpoint_id=row["checkpoint_id"], policy_version=row["policy_version"],
            revision=int(row["revision"]), step_index=int(row["step_index"]),
            weights=(float(w[0]), float(w[1]), float(w[2])), bias=float(row["bias"]),
            cumulative_eta=float(row["cumulative_eta"]), frozen=bool(row["frozen"]),
        )

    def _append_audit(self, event_type: str, ref_id: str, policy_version: str, revision: int, detail: dict) -> None:
        self._conn.execute(
            "INSERT INTO audit_events(event_type, ref_id, policy_version, revision, detail_json) VALUES (?, ?, ?, ?, ?)",
            (event_type, ref_id, policy_version, revision, json.dumps(detail, sort_keys=True)),
        )

    def current_revision(self) -> int:
        with self._lock:
            return self._get_rev()

    def active_policy(self) -> PolicySnapshot:
        with self._lock:
            row = self._conn.execute("SELECT * FROM policy_versions WHERE active = 1 LIMIT 1").fetchone()
            if row is None:
                raise FrozenPolicyError("no active curing policy registered")
            return self._row_to_policy(row)

    def latest_checkpoint(self, policy_version: str | None = None) -> CheckpointState:
        with self._lock:
            if policy_version is not None:
                row = self._conn.execute(
                    "SELECT * FROM checkpoints WHERE policy_version = ? AND frozen = 0 ORDER BY created_seq DESC LIMIT 1",
                    (policy_version,),
                ).fetchone()
            else:
                row = self._conn.execute("SELECT * FROM checkpoints WHERE frozen = 0 ORDER BY created_seq DESC LIMIT 1").fetchone()
            if row is None:
                raise FrozenPolicyError("no unfrozen checkpoint available")
            return self._row_to_checkpoint(row)

    def publish_policy(self, policy: PolicySnapshot, expected_revision: int) -> PolicySnapshot:
        """Activate a new curing policy version using optimistic-lock revision checking."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                cur_rev = self._check_rev(expected_revision)
                if self._conn.execute("SELECT 1 FROM policy_versions WHERE policy_version = ?", (policy.policy_version,)).fetchone():
                    raise OptimisticLockError(f"policy version {policy.policy_version} already exists")
                new_rev = cur_rev + 1
                seq = self._next_seq()
                self._conn.execute("UPDATE policy_versions SET active = 0 WHERE active = 1")
                activated = PolicySnapshot(
                    policy_version=policy.policy_version, revision=new_rev, temp_scale=policy.temp_scale,
                    pressure_scale=policy.pressure_scale, flux_scale=policy.flux_scale,
                    activation_temp_c=policy.activation_temp_c, overcure_temp_c=policy.overcure_temp_c,
                    base_eta=policy.base_eta, step_decay=policy.step_decay,
                    max_grad_norm=policy.max_grad_norm, undercure_min_eq=policy.undercure_min_eq, frozen=False,
                )
                self._insert_policy_row(activated, active=1, seq=seq)
                prev = self._row_to_checkpoint(self._conn.execute("SELECT * FROM checkpoints WHERE frozen = 0 ORDER BY created_seq DESC LIMIT 1").fetchone())
                ckpt_id = f"ckpt-{seq:04d}"
                self._insert_checkpoint_row(ckpt_id, activated.policy_version, new_rev, prev.step_index, prev.weights, prev.bias, prev.cumulative_eta, seq)
                self._set_rev(new_rev)
                self._append_audit("policy_published", activated.policy_version, activated.policy_version, new_rev, {"checkpoint_id": ckpt_id})
                self._conn.execute("COMMIT")
                return activated
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def commit_batch(
        self, *, batch_id: str, press_id: str, policy_version: str, expected_revision: int,
        payload_digest: str, verdict: str, cure_eq: float, new_weights: tuple[float, float, float],
        new_bias: float, cumulative_eta: float,
    ) -> CommitReceipt:
        """Commit batch weights idempotently under BEGIN IMMEDIATE optimistic locking."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute("SELECT * FROM batch_commits WHERE batch_id = ?", (batch_id,)).fetchone()
                if existing is not None:
                    if existing["payload_digest"] != payload_digest:
                        raise OptimisticLockError(f"batch {batch_id} digest mismatch on replay")
                    ckpt_row = self._conn.execute("SELECT step_index FROM checkpoints WHERE checkpoint_id = ?", (existing["checkpoint_id"],)).fetchone()
                    self._conn.execute("COMMIT")
                    return CommitReceipt(
                        batch_id=batch_id, status="deduplicated", policy_version=existing["policy_version"],
                        revision=int(existing["revision"]), step_index=int(ckpt_row["step_index"]) if ckpt_row else 0,
                        checkpoint_id=existing["checkpoint_id"], payload_digest=payload_digest, verdict=existing["verdict"],
                    )

                active_row = self._conn.execute("SELECT * FROM policy_versions WHERE active = 1 LIMIT 1").fetchone()
                if active_row is None or bool(active_row["frozen"]):
                    raise FrozenPolicyError("active policy is missing or frozen")
                if policy_version != active_row["policy_version"]:
                    self._append_audit("stale_version_frozen", batch_id, policy_version, expected_revision, {"active_policy": active_row["policy_version"]})
                    self._conn.execute("COMMIT")
                    raise FrozenPolicyError(f"policy {policy_version} is superseded by {active_row['policy_version']}")

                cur_rev = self._check_rev(expected_revision)
                ckpt_row = self._conn.execute("SELECT step_index FROM checkpoints WHERE frozen = 0 ORDER BY created_seq DESC LIMIT 1").fetchone()
                prev_step = int(ckpt_row["step_index"]) if ckpt_row is not None else 0
                new_step = prev_step + 1 if verdict != "undercure_blocked" else prev_step
                new_rev = cur_rev + 1
                seq = self._next_seq()
                ckpt_id = f"ckpt-{seq:04d}"
                self._insert_checkpoint_row(ckpt_id, policy_version, new_rev, new_step, new_weights, new_bias, cumulative_eta, seq)
                self._conn.execute(
                    "INSERT INTO batch_commits VALUES (?, ?, ?, ?, ?, ?, 'committed', ?, ?, ?)",
                    (batch_id, press_id, policy_version, new_rev, ckpt_id, payload_digest, verdict, float(cure_eq), seq),
                )
                self._set_rev(new_rev)
                self._append_audit("batch_committed", batch_id, policy_version, new_rev, {"verdict": verdict, "cure_eq": round(cure_eq, 8), "checkpoint_id": ckpt_id})
                self._conn.execute("COMMIT")
                return CommitReceipt(
                    batch_id=batch_id, status="committed", policy_version=policy_version, revision=new_rev,
                    step_index=new_step, checkpoint_id=ckpt_id, payload_digest=payload_digest, verdict=verdict,
                )
            except Exception:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise

    def rollback_policy(self, *, target_version: str, expected_revision: int, reason: str = "operator_rollback") -> dict:
        """Roll back to target_version and freeze superseded policies, batches, and checkpoints."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                cur_rev = self._check_rev(expected_revision)
                target_row = self._conn.execute("SELECT * FROM policy_versions WHERE policy_version = ?", (target_version,)).fetchone()
                if target_row is None:
                    raise ValueError(f"unknown target policy version: {target_version}")
                frozen_batches = [
                    r["batch_id"] for r in self._conn.execute(
                        "SELECT batch_id FROM batch_commits WHERE policy_version != ? AND status = 'committed'", (target_version,)
                    ).fetchall()
                ]
                self._conn.execute("UPDATE policy_versions SET active = 0, frozen = 1 WHERE created_seq > ?", (int(target_row["created_seq"]),))
                self._conn.execute("UPDATE policy_versions SET active = 1, frozen = 0 WHERE policy_version = ?", (target_version,))
                self._conn.execute("UPDATE batch_commits SET status = 'frozen' WHERE policy_version != ? AND status = 'committed'", (target_version,))
                self._conn.execute("UPDATE checkpoints SET frozen = 1 WHERE policy_version != ?", (target_version,))
                restored = self._conn.execute("SELECT checkpoint_id FROM checkpoints WHERE policy_version = ? AND frozen = 0 ORDER BY created_seq DESC LIMIT 1", (target_version,)).fetchone()
                new_rev = cur_rev + 1
                self._set_rev(new_rev)
                res = {"rolled_back_to": target_version, "revision": new_rev, "frozen_batches": frozen_batches, "restored_checkpoint_id": restored["checkpoint_id"] if restored else None}
                self._append_audit("policy_rollback", target_version, target_version, new_rev, {"reason": reason, **res})
                self._conn.execute("COMMIT")
                return res
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def retract_batch(self, *, batch_id: str, expected_revision: int, reason: str = "late_retraction") -> dict:
        """Retract a committed batch and freeze all dependent downstream batches/checkpoints."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                cur_rev = self._check_rev(expected_revision)
                target = self._conn.execute("SELECT * FROM batch_commits WHERE batch_id = ?", (batch_id,)).fetchone()
                if target is None:
                    raise ValueError(f"unknown batch_id: {batch_id}")
                target_seq = int(target["created_seq"])
                frozen_batches = [
                    r["batch_id"] for r in self._conn.execute(
                        "SELECT batch_id FROM batch_commits WHERE created_seq > ? AND status = 'committed'", (target_seq,)
                    ).fetchall()
                ]
                self._conn.execute("UPDATE batch_commits SET status = 'retracted' WHERE batch_id = ?", (batch_id,))
                self._conn.execute("UPDATE batch_commits SET status = 'frozen' WHERE created_seq > ? AND status = 'committed'", (target_seq,))
                self._conn.execute("UPDATE checkpoints SET frozen = 1 WHERE created_seq >= ?", (target_seq,))
                restored = self._conn.execute("SELECT checkpoint_id FROM checkpoints WHERE frozen = 0 ORDER BY created_seq DESC LIMIT 1").fetchone()
                new_rev = cur_rev + 1
                self._set_rev(new_rev)
                res = {"retracted_batch": batch_id, "revision": new_rev, "frozen_batches": frozen_batches, "restored_checkpoint_id": restored["checkpoint_id"] if restored else None}
                self._append_audit("batch_retracted", batch_id, target["policy_version"], new_rev, {"reason": reason, **res})
                self._conn.execute("COMMIT")
                return res
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def save_batch_source(
        self, *, batch_id: str, press_id: str, policy_version: str,
        window_start_ms: int, window_end_ms: int, micro_batch_size: int | None,
        payload_json: str, source_digest: str,
    ) -> None:
        """Persist the raw telemetry bundle so a retracted suffix can be recomputed."""
        with self._lock:
            seq = self._next_seq()
            self._conn.execute(
                "INSERT OR REPLACE INTO batch_sources VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (batch_id, press_id, policy_version, window_start_ms, window_end_ms,
                 micro_batch_size, payload_json, source_digest, seq),
            )

    def get_batch_source(self, batch_id: str) -> sqlite3.Row | None:
        with self._lock:
            return self._conn.execute(
                "SELECT * FROM batch_sources WHERE batch_id = ?", (batch_id,)
            ).fetchone()

    def get_batch(self, batch_id: str) -> BatchCommitRecord | None:
        with self._lock:
            r = self._conn.execute(
                "SELECT * FROM batch_commits WHERE batch_id = ?", (batch_id,)
            ).fetchone()
        if r is None:
            return None
        return BatchCommitRecord(
            batch_id=r["batch_id"], press_id=r["press_id"], policy_version=r["policy_version"],
            revision=int(r["revision"]), checkpoint_id=r["checkpoint_id"], payload_digest=r["payload_digest"],
            status=r["status"], verdict=r["verdict"], cure_eq=float(r["cure_eq"]), created_seq=int(r["created_seq"]),
        )

    def get_checkpoint(self, checkpoint_id: str) -> CheckpointState | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM checkpoints WHERE checkpoint_id = ?", (checkpoint_id,)
            ).fetchone()
        return self._row_to_checkpoint(row) if row is not None else None

    def get_recovery_run(self, recovery_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM recovery_runs WHERE recovery_id = ?", (recovery_id,)
            ).fetchone()
        if row is None:
            return None
        return {
            "recovery_id": row["recovery_id"],
            "retracted_batch_id": row["retracted_batch_id"],
            "policy_version": row["policy_version"],
            "base_revision": int(row["base_revision"]),
            "request_digest": row["request_digest"],
            "status": row["status"],
            "detail": json.loads(row["detail_json"]),
            "created_seq": int(row["created_seq"]),
        }

    def apply_recovery(
        self, *, recovery_id: str, retracted_batch_id: str, policy_version: str,
        expected_revision: int, request_digest: str, entries: list[dict], scope_mode: str = "full",
    ) -> dict:
        """Atomically restore recomputed batch accounts under the revision fence.

        A repeated ``recovery_id`` with the same request digest is a retry and
        returns ``deduplicated`` without posting anything. A stale revision or
        superseded/frozen policy aborts the whole transaction, so old recomputed
        results can never overwrite a newer process-version ledger.
        """
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute(
                    "SELECT * FROM recovery_runs WHERE recovery_id = ?", (recovery_id,)
                ).fetchone()
                if existing is not None:
                    if existing["request_digest"] != request_digest:
                        raise OptimisticLockError(
                            f"recovery {recovery_id} request digest mismatch on retry"
                        )
                    detail = json.loads(existing["detail_json"])
                    self._conn.execute("COMMIT")
                    return {
                        "status": "deduplicated",
                        "recovery_id": recovery_id,
                        "revision_after": int(detail.get("revision_after", existing["base_revision"])),
                        "applied_batch_ids": tuple(detail.get("applied_batch_ids", ())),
                    }

                cur_rev = self._check_rev(expected_revision)
                active_row = self._conn.execute(
                    "SELECT * FROM policy_versions WHERE active = 1 LIMIT 1"
                ).fetchone()
                if active_row is None or bool(active_row["frozen"]):
                    raise FrozenPolicyError("active policy is missing or frozen")
                if policy_version != active_row["policy_version"]:
                    raise FrozenPolicyError(
                        f"recovery targets policy {policy_version} but active is "
                        f"{active_row['policy_version']}; stale results cannot overwrite the new ledger"
                    )

                applied: list[str] = []
                checkpoint_ids: list[str] = []
                final_rev = cur_rev
                for idx, entry in enumerate(entries):
                    bid = entry["batch_id"]
                    target = self._conn.execute(
                        "SELECT batch_id FROM batch_commits WHERE batch_id = ?", (bid,)
                    ).fetchone()
                    if target is None:
                        raise ValueError(f"recovery entry references unknown batch_id: {bid}")
                    new_rev = cur_rev + idx + 1
                    seq = self._next_seq()
                    ckpt_id = f"ckpt-{seq:04d}"
                    self._insert_checkpoint_row(
                        ckpt_id, policy_version, new_rev, int(entry["step_index"]),
                        tuple(entry["weights"]), float(entry["bias"]),
                        float(entry["cumulative_eta"]), seq,
                    )
                    self._conn.execute(
                        "UPDATE batch_commits SET press_id = ?, policy_version = ?, revision = ?, "
                        "checkpoint_id = ?, payload_digest = ?, status = 'committed', verdict = ?, cure_eq = ? "
                        "WHERE batch_id = ?",
                        (
                            entry["press_id"], policy_version, new_rev, ckpt_id,
                            entry["payload_digest"], entry["verdict"], float(entry["cure_eq"]), bid,
                        ),
                    )
                    self._append_audit(
                        "batch_recovered", bid, policy_version, new_rev,
                        {
                            "recovery_id": recovery_id, "retracted_batch": retracted_batch_id,
                            "verdict": entry["verdict"], "cure_eq": round(float(entry["cure_eq"]), 8),
                            "checkpoint_id": ckpt_id, "scope_mode": scope_mode,
                        },
                    )
                    applied.append(bid)
                    checkpoint_ids.append(ckpt_id)
                    final_rev = new_rev

                self._set_rev(final_rev)
                detail = {
                    "scope_mode": scope_mode,
                    "applied_batch_ids": applied,
                    "checkpoint_ids": checkpoint_ids,
                    "revision_after": final_rev,
                }
                seq = self._next_seq()
                self._conn.execute(
                    "INSERT INTO recovery_runs VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (recovery_id, retracted_batch_id, policy_version, cur_rev, request_digest,
                     "applied", json.dumps(detail, sort_keys=True), seq),
                )
                self._append_audit(
                    "recovery_applied", recovery_id, policy_version, final_rev,
                    {"retracted_batch": retracted_batch_id, **detail},
                )
                self._conn.execute("COMMIT")
                return {
                    "status": "applied",
                    "recovery_id": recovery_id,
                    "revision_before": cur_rev,
                    "revision_after": final_rev,
                    "applied_batch_ids": tuple(applied),
                    "checkpoint_ids": tuple(checkpoint_ids),
                }
            except Exception:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise

    def list_batches(self, limit: int = 50) -> list[BatchCommitRecord]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM batch_commits ORDER BY created_seq DESC LIMIT ?", (limit,)).fetchall()
            return [
                BatchCommitRecord(
                    batch_id=r["batch_id"], press_id=r["press_id"], policy_version=r["policy_version"],
                    revision=int(r["revision"]), checkpoint_id=r["checkpoint_id"], payload_digest=r["payload_digest"],
                    status=r["status"], verdict=r["verdict"], cure_eq=float(r["cure_eq"]), created_seq=int(r["created_seq"]),
                )
                for r in rows
            ]

    def list_audit_events(self, limit: int = 50) -> list[dict]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM audit_events ORDER BY event_id DESC LIMIT ?", (limit,)).fetchall()
            return [
                {"event_id": int(r["event_id"]), "event_type": r["event_type"], "ref_id": r["ref_id"], "policy_version": r["policy_version"], "revision": int(r["revision"]), "detail": json.loads(r["detail_json"])}
                for r in rows
            ]

    def get_state_summary(self) -> dict:
        with self._lock:
            policy = self.active_policy()
            ckpt = self.latest_checkpoint()
            counts = {r["status"]: int(r["cnt"]) for r in self._conn.execute("SELECT status, COUNT(*) AS cnt FROM batch_commits GROUP BY status").fetchall()}
            return {
                "policy_version": policy.policy_version, "revision": self._get_rev(), "frozen": policy.frozen,
                "checkpoint_id": ckpt.checkpoint_id, "step_index": ckpt.step_index,
                "weights": list(ckpt.weights), "bias": ckpt.bias, "cumulative_eta": ckpt.cumulative_eta, "batch_counts": counts,
            }
