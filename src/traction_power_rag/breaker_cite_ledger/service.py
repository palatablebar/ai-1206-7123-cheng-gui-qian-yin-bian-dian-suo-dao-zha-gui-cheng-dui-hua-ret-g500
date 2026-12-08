"""SHA-256 hash-chained citation checklist ledger with atomic fsync export."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from traction_power_rag.breaker_cite_ledger.contracts import (
    ChainVerificationReport,
    GENESIS_HASH,
    LedgerAppendRequest,
    LedgerEntry,
    LedgerSummaryCache,
    StaleLedgerConfigError,
)
from traction_power_rag.traction_wal_db import TractionWalDatabase, utc_now_iso


def compute_entry_hash(row_without_hash: dict[str, Any], prev_hash: str) -> str:
    """Compute deterministic SHA-256 hash chaining entry fields to previous entry hash."""
    canonical = json.dumps(row_without_hash, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    material = f"{canonical}|{prev_hash}"
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


class BreakerCiteLedgerService:
    """Persists tamper-evident switching checklist audit entries and exports atomic JSON."""

    def __init__(self, db: TractionWalDatabase, config_hash: str = "bootstrap") -> None:
        self.db = db
        self._config_hash = config_hash
        self._summary_cache: LedgerSummaryCache | None = None
        self.invalidation_count = 0
        self.cache_hits = 0
        self.cache_misses = 0

    @property
    def config_hash(self) -> str:
        """Return active config_hash bound to this ledger."""
        return self._config_hash

    def invalidate(self, new_config_hash: str) -> None:
        """Invalidate cached ledger summary when upstream SOP edition state changes."""
        if new_config_hash != self._config_hash or self._summary_cache is not None:
            self._summary_cache = None
            self.invalidation_count += 1
        self._config_hash = new_config_hash

    def append_checklist(self, request: LedgerAppendRequest) -> LedgerEntry:
        """Validate config_hash currency, link SHA-256 chain, and persist to SQLite WAL."""
        if request.config_hash != self._config_hash:
            raise StaleLedgerConfigError(request.config_hash, self._config_hash)

        existing = self.db.list_ledger_rows()
        prev_hash = existing[-1]["entry_hash"] if existing else GENESIS_HASH
        next_seq_hint = (existing[-1]["seq"] + 1) if existing else 1
        created_at = utc_now_iso()
        entry_id = f"CHK-{next_seq_hint:05d}-{hashlib.sha256(f'{request.query_id}:{created_at}'.encode('utf-8')).hexdigest()[:8]}"

        hash_material = {
            "entry_id": entry_id,
            "config_hash": request.config_hash,
            "query_id": request.query_id,
            "operator_id": request.operator_id,
            "role_level": request.role_level,
            "decision": request.decision,
            "abstain_code": request.abstain_code,
            "cited_rev_ids": list(request.cited_rev_ids),
            "blocked_rev_ids": list(request.blocked_rev_ids),
            "payload": request.payload,
            "created_at_utc": created_at,
        }
        entry_hash = compute_entry_hash(hash_material, prev_hash)

        row_data = {
            "entry_id": entry_id,
            "config_hash": request.config_hash,
            "query_id": request.query_id,
            "operator_id": request.operator_id,
            "role_level": request.role_level,
            "decision": request.decision,
            "abstain_code": request.abstain_code,
            "cited_rev_ids": list(request.cited_rev_ids),
            "blocked_rev_ids": list(request.blocked_rev_ids),
            "prev_hash": prev_hash,
            "entry_hash": entry_hash,
            "payload": request.payload,
            "created_at_utc": created_at,
        }
        seq = self.db.append_ledger_row(row_data)
        self._summary_cache = None

        return LedgerEntry(
            seq=seq,
            entry_id=entry_id,
            config_hash=request.config_hash,
            query_id=request.query_id,
            operator_id=request.operator_id,
            role_level=request.role_level,
            decision=request.decision,
            abstain_code=request.abstain_code,
            cited_rev_ids=tuple(request.cited_rev_ids),
            blocked_rev_ids=tuple(request.blocked_rev_ids),
            prev_hash=prev_hash,
            entry_hash=entry_hash,
            payload=request.payload,
            created_at_utc=created_at,
        )

    def list_entries(self) -> tuple[LedgerEntry, ...]:
        """Load all persisted checklist entries in sequence order."""
        rows = self.db.list_ledger_rows()
        return tuple(
            LedgerEntry(
                seq=int(r["seq"]),
                entry_id=str(r["entry_id"]),
                config_hash=str(r["config_hash"]),
                query_id=str(r["query_id"]),
                operator_id=str(r["operator_id"]),
                role_level=str(r["role_level"]),
                decision=str(r["decision"]),
                abstain_code=r["abstain_code"],
                cited_rev_ids=tuple(r["cited_rev_ids"]),
                blocked_rev_ids=tuple(r["blocked_rev_ids"]),
                prev_hash=str(r["prev_hash"]),
                entry_hash=str(r["entry_hash"]),
                payload=dict(r["payload"]),
                created_at_utc=str(r["created_at_utc"]),
            )
            for r in rows
        )

    def verify_chain(self) -> ChainVerificationReport:
        """Recompute every SHA-256 link from GENESIS to verify tamper-evidence."""
        rows = self.db.list_ledger_rows()
        expected_prev = GENESIS_HASH
        for row in rows:
            if row["prev_hash"] != expected_prev:
                return ChainVerificationReport(
                    intact=False,
                    checked_count=len(rows),
                    head_hash=expected_prev,
                    broken_seq=int(row["seq"]),
                    reason="PREV_HASH_MISMATCH",
                    config_hash=self._config_hash,
                )
            material = {
                "entry_id": row["entry_id"],
                "config_hash": row["config_hash"],
                "query_id": row["query_id"],
                "operator_id": row["operator_id"],
                "role_level": row["role_level"],
                "decision": row["decision"],
                "abstain_code": row["abstain_code"],
                "cited_rev_ids": list(row["cited_rev_ids"]),
                "blocked_rev_ids": list(row["blocked_rev_ids"]),
                "payload": row["payload"],
                "created_at_utc": row["created_at_utc"],
            }
            recomputed = compute_entry_hash(material, expected_prev)
            if recomputed != row["entry_hash"]:
                return ChainVerificationReport(
                    intact=False,
                    checked_count=len(rows),
                    head_hash=expected_prev,
                    broken_seq=int(row["seq"]),
                    reason="ENTRY_HASH_TAMPERED",
                    config_hash=self._config_hash,
                )
            expected_prev = str(row["entry_hash"])

        return ChainVerificationReport(
            intact=True,
            checked_count=len(rows),
            head_hash=expected_prev,
            broken_seq=None,
            reason="CHAIN_INTACT" if rows else "EMPTY_CHAIN",
            config_hash=self._config_hash,
        )

    def get_summary(self) -> LedgerSummaryCache:
        """Return config_hash-bound cached ledger counts."""
        if self._summary_cache is not None and self._summary_cache.config_hash == self._config_hash:
            self.cache_hits += 1
            return self._summary_cache

        self.cache_misses += 1
        entries = self.list_entries()
        answer_count = sum(1 for e in entries if e.decision == "ANSWER")
        acl_denied_count = sum(1 for e in entries if e.abstain_code == "ACL_DENIED")
        abstain_count = sum(1 for e in entries if e.decision == "ABSTAIN")
        head_hash = entries[-1].entry_hash if entries else GENESIS_HASH
        summary = LedgerSummaryCache(
            config_hash=self._config_hash,
            total_entries=len(entries),
            answer_count=answer_count,
            acl_denied_count=acl_denied_count,
            abstain_count=abstain_count,
            head_hash=head_hash,
        )
        self._summary_cache = summary
        return summary

    def export_atomic_json(self, output_path: str | Path) -> dict[str, Any]:
        """Atomically export full ledger and chain proof via fsync + os.replace."""
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        verification = self.verify_chain()
        entries = self.list_entries()
        export_doc = {
            "config_hash": self._config_hash,
            "verification": verification.to_dict(),
            "entries": [e.to_dict() for e in entries],
        }
        serialized = json.dumps(export_doc, ensure_ascii=False, indent=2)
        tmp_path = target.with_name(f".{target.name}.tmp.{os.getpid()}")
        with open(tmp_path, "w", encoding="utf-8") as fh:
            fh.write(serialized)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
        return {
            "output_path": str(target),
            "bytes_written": len(serialized.encode("utf-8")),
            "entry_count": len(entries),
            "intact": verification.intact,
            "head_hash": verification.head_hash,
        }
