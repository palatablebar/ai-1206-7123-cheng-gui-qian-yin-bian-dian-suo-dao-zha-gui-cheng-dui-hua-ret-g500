"""SQLite WAL persistence layer with BEGIN IMMEDIATE optimistic locking."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class TractionStorageError(RuntimeError):
    """Base persistence error for traction power SOP storage."""


class StaleEditionVersionError(TractionStorageError):
    """Raised when expected_version does not match current active_version."""

    def __init__(self, expected_version: int, actual_version: int) -> None:
        self.expected_version = expected_version
        self.actual_version = actual_version
        super().__init__(
            f"Stale edition version: expected {expected_version}, actual {actual_version}"
        )


def utc_now_iso() -> str:
    """Return current UTC timestamp formatted with Z suffix."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def compute_config_hash(policy: dict[str, Any], revisions: list[dict[str, Any]]) -> str:
    """Compute deterministic SHA-256 hash over policy rules and revision snapshot."""
    sorted_revs = sorted(
        revisions,
        key=lambda r: (
            str(r.get("rev_id", "")),
            int(r.get("version_num", 0)),
            str(r.get("status", "")),
        ),
    )
    payload = {
        "policy": policy,
        "revisions": [
            {
                "rev_id": r["rev_id"],
                "clause_id": r["clause_id"],
                "version_num": int(r["version_num"]),
                "voltage_level": r["voltage_level"],
                "effective_start_utc": r["effective_start_utc"],
                "effective_end_utc": r.get("effective_end_utc"),
                "supersedes_rev_id": r.get("supersedes_rev_id"),
                "requires_rev_ids": list(r.get("requires_rev_ids") or []),
                "status": r["status"],
                "content": r["content"],
            }
            for r in sorted_revs
        ],
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class TractionWalDatabase:
    """Manages SQLite WAL schema, optimistic versioned editions, and ledger persistence."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def connect(self) -> sqlite3.Connection:
        """Open a configured SQLite connection with WAL mode and busy timeout."""
        conn = sqlite3.connect(str(self.db_path), timeout=5.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA busy_timeout=5000")
        return conn

    def _init_schema(self) -> None:
        conn = self.connect()
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS policy_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    active_version INTEGER NOT NULL,
                    config_hash TEXT NOT NULL,
                    policy_json TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS edition_revisions (
                    rev_id TEXT PRIMARY KEY,
                    clause_id TEXT NOT NULL,
                    version_num INTEGER NOT NULL,
                    title TEXT NOT NULL,
                    voltage_level TEXT NOT NULL,
                    equipment_code TEXT NOT NULL,
                    effective_start_utc TEXT NOT NULL,
                    effective_end_utc TEXT,
                    supersedes_rev_id TEXT,
                    requires_rev_ids_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS edition_events (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_type TEXT NOT NULL,
                    rev_id TEXT NOT NULL,
                    version_from INTEGER NOT NULL,
                    version_to INTEGER NOT NULL,
                    config_hash TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS cite_ledger_entries (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    entry_id TEXT UNIQUE NOT NULL,
                    config_hash TEXT NOT NULL,
                    query_id TEXT NOT NULL,
                    operator_id TEXT NOT NULL,
                    role_level TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    abstain_code TEXT,
                    cited_rev_ids_json TEXT NOT NULL,
                    blocked_rev_ids_json TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    entry_hash TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL
                );
                """
            )
        finally:
            conn.close()

    def bootstrap_if_empty(self, policy: dict[str, Any], seed_revisions: list[dict[str, Any]]) -> dict[str, Any]:
        """Seed initial policy_state and edition_revisions idempotently inside BEGIN IMMEDIATE."""
        conn = self.connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT active_version, config_hash, policy_json, updated_at_utc FROM policy_state WHERE id = 1").fetchone()
            if row is not None:
                revs = self._fetch_revisions(conn)
                conn.execute("COMMIT")
                return {
                    "active_version": int(row["active_version"]),
                    "config_hash": row["config_hash"],
                    "policy": json.loads(row["policy_json"]),
                    "updated_at_utc": row["updated_at_utc"],
                    "revisions": revs,
                }
            now = utc_now_iso()
            for rev in seed_revisions:
                conn.execute(
                    """
                    INSERT INTO edition_revisions (
                        rev_id, clause_id, version_num, title, voltage_level,
                        equipment_code, effective_start_utc, effective_end_utc,
                        supersedes_rev_id, requires_rev_ids_json, status, content, created_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        rev["rev_id"],
                        rev["clause_id"],
                        int(rev["version_num"]),
                        rev["title"],
                        rev["voltage_level"],
                        rev["equipment_code"],
                        rev["effective_start_utc"],
                        rev.get("effective_end_utc"),
                        rev.get("supersedes_rev_id"),
                        json.dumps(list(rev.get("requires_rev_ids") or []), ensure_ascii=False),
                        rev["status"],
                        rev["content"],
                        now,
                    ),
                )
            initial_version = int(policy.get("initial_version", 1))
            cfg_hash = compute_config_hash(policy, seed_revisions)
            conn.execute(
                """
                INSERT INTO policy_state (id, active_version, config_hash, policy_json, updated_at_utc)
                VALUES (1, ?, ?, ?, ?)
                """,
                (initial_version, cfg_hash, json.dumps(policy, ensure_ascii=False, sort_keys=True), now),
            )
            conn.execute(
                """
                INSERT INTO edition_events (event_type, rev_id, version_from, version_to, config_hash, actor, reason, created_at_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                ("BOOTSTRAP", "*", 0, initial_version, cfg_hash, "system", "Initial SOP seed load", now),
            )
            revs = self._fetch_revisions(conn)
            conn.execute("COMMIT")
            return {
                "active_version": initial_version,
                "config_hash": cfg_hash,
                "policy": policy,
                "updated_at_utc": now,
                "revisions": revs,
            }
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def _fetch_revisions(self, conn: sqlite3.Connection) -> list[dict[str, Any]]:
        rows = conn.execute(
            """
            SELECT rev_id, clause_id, version_num, title, voltage_level,
                   equipment_code, effective_start_utc, effective_end_utc,
                   supersedes_rev_id, requires_rev_ids_json, status, content, created_at_utc
            FROM edition_revisions
            ORDER BY clause_id ASC, version_num ASC, rev_id ASC
            """
        ).fetchall()
        result: list[dict[str, Any]] = []
        for row in rows:
            result.append(
                {
                    "rev_id": row["rev_id"],
                    "clause_id": row["clause_id"],
                    "version_num": int(row["version_num"]),
                    "title": row["title"],
                    "voltage_level": row["voltage_level"],
                    "equipment_code": row["equipment_code"],
                    "effective_start_utc": row["effective_start_utc"],
                    "effective_end_utc": row["effective_end_utc"],
                    "supersedes_rev_id": row["supersedes_rev_id"],
                    "requires_rev_ids": json.loads(row["requires_rev_ids_json"]),
                    "status": row["status"],
                    "content": row["content"],
                    "created_at_utc": row["created_at_utc"],
                }
            )
        return result

    def read_state(self) -> dict[str, Any]:
        """Read current policy state, revisions, and recent events."""
        conn = self.connect()
        try:
            row = conn.execute(
                "SELECT active_version, config_hash, policy_json, updated_at_utc FROM policy_state WHERE id = 1"
            ).fetchone()
            if row is None:
                raise TractionStorageError("policy_state is not initialized")
            revs = self._fetch_revisions(conn)
            events = [
                dict(ev)
                for ev in conn.execute(
                    "SELECT seq, event_type, rev_id, version_from, version_to, config_hash, actor, reason, created_at_utc FROM edition_events ORDER BY seq ASC"
                ).fetchall()
            ]
            return {
                "active_version": int(row["active_version"]),
                "config_hash": row["config_hash"],
                "policy": json.loads(row["policy_json"]),
                "updated_at_utc": row["updated_at_utc"],
                "revisions": revs,
                "events": events,
            }
        finally:
            conn.close()

    def apply_revision_mutation(
        self,
        expected_version: int,
        event_type: str,
        actor: str,
        reason: str,
        revision_payload: dict[str, Any] | None = None,
        revoke_rev_id: str | None = None,
    ) -> dict[str, Any]:
        """Execute optimistic-locked publish or revoke inside BEGIN IMMEDIATE."""
        conn = self.connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT active_version, config_hash, policy_json FROM policy_state WHERE id = 1"
            ).fetchone()
            if row is None:
                raise TractionStorageError("policy_state is not initialized")
            current_version = int(row["active_version"])
            if expected_version != current_version:
                raise StaleEditionVersionError(expected_version, current_version)
            policy = json.loads(row["policy_json"])
            now = utc_now_iso()
            target_rev_id = ""
            if event_type == "PUBLISH":
                if revision_payload is None:
                    raise TractionStorageError("revision_payload required for PUBLISH")
                target_rev_id = str(revision_payload["rev_id"])
                existing = conn.execute(
                    "SELECT rev_id FROM edition_revisions WHERE rev_id = ?", (target_rev_id,)
                ).fetchone()
                if existing is not None:
                    raise TractionStorageError(f"Revision {target_rev_id} already exists")
                supersedes_id = revision_payload.get("supersedes_rev_id")
                if supersedes_id:
                    conn.execute(
                        "UPDATE edition_revisions SET status = 'SUPERSEDED' WHERE rev_id = ? AND status = 'ACTIVE'",
                        (supersedes_id,),
                    )
                conn.execute(
                    """
                    INSERT INTO edition_revisions (
                        rev_id, clause_id, version_num, title, voltage_level,
                        equipment_code, effective_start_utc, effective_end_utc,
                        supersedes_rev_id, requires_rev_ids_json, status, content, created_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        target_rev_id,
                        revision_payload["clause_id"],
                        int(revision_payload["version_num"]),
                        revision_payload["title"],
                        revision_payload["voltage_level"],
                        revision_payload["equipment_code"],
                        revision_payload["effective_start_utc"],
                        revision_payload.get("effective_end_utc"),
                        supersedes_id,
                        json.dumps(list(revision_payload.get("requires_rev_ids") or []), ensure_ascii=False),
                        str(revision_payload.get("status", "ACTIVE")),
                        revision_payload["content"],
                        now,
                    ),
                )
            elif event_type == "REVOKE":
                if not revoke_rev_id:
                    raise TractionStorageError("revoke_rev_id required for REVOKE")
                target_rev_id = revoke_rev_id
                existing = conn.execute(
                    "SELECT status FROM edition_revisions WHERE rev_id = ?", (target_rev_id,)
                ).fetchone()
                if existing is None:
                    raise TractionStorageError(f"Revision {target_rev_id} not found")
                conn.execute(
                    "UPDATE edition_revisions SET status = 'REVOKED' WHERE rev_id = ?",
                    (target_rev_id,),
                )
            else:
                raise TractionStorageError(f"Unsupported event_type: {event_type}")

            revs = self._fetch_revisions(conn)
            new_version = current_version + 1
            new_hash = compute_config_hash(policy, revs)
            conn.execute(
                "UPDATE policy_state SET active_version = ?, config_hash = ?, updated_at_utc = ? WHERE id = 1",
                (new_version, new_hash, now),
            )
            conn.execute(
                """
                INSERT INTO edition_events (event_type, rev_id, version_from, version_to, config_hash, actor, reason, created_at_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (event_type, target_rev_id, current_version, new_version, new_hash, actor, reason, now),
            )
            conn.execute("COMMIT")
            return {
                "active_version": new_version,
                "previous_version": current_version,
                "config_hash": new_hash,
                "updated_at_utc": now,
                "rev_id": target_rev_id,
                "revisions": revs,
            }
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def append_ledger_row(self, row_data: dict[str, Any]) -> int:
        """Insert a hash-chained citation ledger entry inside BEGIN IMMEDIATE."""
        conn = self.connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """
                INSERT INTO cite_ledger_entries (
                    entry_id, config_hash, query_id, operator_id, role_level,
                    decision, abstain_code, cited_rev_ids_json, blocked_rev_ids_json,
                    prev_hash, entry_hash, payload_json, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row_data["entry_id"],
                    row_data["config_hash"],
                    row_data["query_id"],
                    row_data["operator_id"],
                    row_data["role_level"],
                    row_data["decision"],
                    row_data.get("abstain_code"),
                    json.dumps(row_data["cited_rev_ids"], ensure_ascii=False),
                    json.dumps(row_data["blocked_rev_ids"], ensure_ascii=False),
                    row_data["prev_hash"],
                    row_data["entry_hash"],
                    json.dumps(row_data["payload"], ensure_ascii=False, sort_keys=True),
                    row_data["created_at_utc"],
                ),
            )
            seq = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
            conn.execute("COMMIT")
            return seq
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def list_ledger_rows(self) -> list[dict[str, Any]]:
        """Read all ledger entries ordered strictly by sequence number."""
        conn = self.connect()
        try:
            rows = conn.execute(
                """
                SELECT seq, entry_id, config_hash, query_id, operator_id, role_level,
                       decision, abstain_code, cited_rev_ids_json, blocked_rev_ids_json,
                       prev_hash, entry_hash, payload_json, created_at_utc
                FROM cite_ledger_entries
                ORDER BY seq ASC
                """
            ).fetchall()
            return [
                {
                    "seq": int(r["seq"]),
                    "entry_id": r["entry_id"],
                    "config_hash": r["config_hash"],
                    "query_id": r["query_id"],
                    "operator_id": r["operator_id"],
                    "role_level": r["role_level"],
                    "decision": r["decision"],
                    "abstain_code": r["abstain_code"],
                    "cited_rev_ids": json.loads(r["cited_rev_ids_json"]),
                    "blocked_rev_ids": json.loads(r["blocked_rev_ids_json"]),
                    "prev_hash": r["prev_hash"],
                    "entry_hash": r["entry_hash"],
                    "payload": json.loads(r["payload_json"]),
                    "created_at_utc": r["created_at_utc"],
                }
                for r in rows
            ]
        finally:
            conn.close()
