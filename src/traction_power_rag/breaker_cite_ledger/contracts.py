"""Data contracts for SHA-256 hash-chained citation checklists and ACL audit logs."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


GENESIS_HASH = "GENESIS"


class StaleLedgerConfigError(ValueError):
    """Raised when attempting to append a checklist generated under an outdated config_hash."""

    def __init__(self, expected_hash: str, active_hash: str) -> None:
        self.expected_hash = expected_hash
        self.active_hash = active_hash
        super().__init__(
            f"Stale config_hash for ledger write: got {expected_hash}, active {active_hash}"
        )


@dataclass(frozen=True)
class LedgerAppendRequest:
    """Payload to record a switching checklist decision or ACL interception event."""

    query_id: str
    operator_id: str
    role_level: str
    decision: str
    abstain_code: str | None
    cited_rev_ids: tuple[str, ...]
    blocked_rev_ids: tuple[str, ...]
    config_hash: str
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class LedgerEntry:
    """Immutable hash-chained checklist audit entry stored in SQLite WAL."""

    seq: int
    entry_id: str
    config_hash: str
    query_id: str
    operator_id: str
    role_level: str
    decision: str
    abstain_code: str | None
    cited_rev_ids: tuple[str, ...]
    blocked_rev_ids: tuple[str, ...]
    prev_hash: str
    entry_hash: str
    payload: dict[str, Any]
    created_at_utc: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize ledger entry into JSON-compatible dictionary."""
        return {
            "seq": self.seq,
            "entry_id": self.entry_id,
            "config_hash": self.config_hash,
            "query_id": self.query_id,
            "operator_id": self.operator_id,
            "role_level": self.role_level,
            "decision": self.decision,
            "abstain_code": self.abstain_code,
            "cited_rev_ids": list(self.cited_rev_ids),
            "blocked_rev_ids": list(self.blocked_rev_ids),
            "prev_hash": self.prev_hash,
            "entry_hash": self.entry_hash,
            "payload": self.payload,
            "created_at_utc": self.created_at_utc,
        }


@dataclass(frozen=True)
class ChainVerificationReport:
    """Integrity audit report across the entire SHA-256 ledger chain."""

    intact: bool
    checked_count: int
    head_hash: str
    broken_seq: int | None
    reason: str
    config_hash: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize verification report."""
        return asdict(self)


@dataclass(frozen=True)
class LedgerSummaryCache:
    """Cached ledger statistics bound strictly to current config_hash."""

    config_hash: str
    total_entries: int
    answer_count: int
    acl_denied_count: int
    abstain_count: int
    head_hash: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize summary cache snapshot."""
        return asdict(self)
