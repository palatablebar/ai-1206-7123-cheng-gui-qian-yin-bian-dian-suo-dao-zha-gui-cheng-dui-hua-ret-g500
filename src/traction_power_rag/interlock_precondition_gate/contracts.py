"""Data contracts for interlock precondition gating of checklist issuance."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


PRECONDITION_SATISFIED = "PRECONDITION_SATISFIED"
PRECONDITION_MISSING = "PRECONDITION_MISSING"
PRECONDITION_REVOKED = "PRECONDITION_REVOKED"
PRECONDITION_SUPERSEDED = "PRECONDITION_SUPERSEDED"
PRECONDITION_NOT_EFFECTIVE = "PRECONDITION_NOT_EFFECTIVE"
PRECONDITION_ACL_DENIED = "PRECONDITION_ACL_DENIED"

BLOCKING_REASON_CODES: tuple[str, ...] = (
    PRECONDITION_MISSING,
    PRECONDITION_REVOKED,
    PRECONDITION_SUPERSEDED,
    PRECONDITION_NOT_EFFECTIVE,
    PRECONDITION_ACL_DENIED,
)


@dataclass(frozen=True)
class PreconditionCheck:
    """Single interlock precondition verdict for one dependent SOP revision.

    When the operator lacks ACL permission to view the precondition rule, the
    verdict is ``masked`` and ``precondition_rev_id`` is ``None`` so that neither
    the id nor the content of the out-of-authority rule leaks into checklists.
    """

    dependent_rev_id: str
    precondition_rev_id: str | None
    satisfied: bool
    reason_code: str
    masked: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize check verdict (leak-safe: masked entries carry no rule id)."""
        return {
            "dependent_rev_id": self.dependent_rev_id,
            "precondition_rev_id": self.precondition_rev_id,
            "satisfied": self.satisfied,
            "reason_code": self.reason_code,
            "masked": self.masked,
        }


@dataclass(frozen=True)
class PreconditionGateReport:
    """Gate output: which ACL-admitted revisions may still issue checklists."""

    config_hash: str
    query_utc: str
    issuable_rev_ids: tuple[str, ...]
    blocked_rev_ids: tuple[str, ...]
    checks: tuple[PreconditionCheck, ...]

    @property
    def all_clear(self) -> bool:
        """True when every admitted revision cleared its interlock preconditions."""
        return not self.blocked_rev_ids

    @property
    def blocking_reason_codes(self) -> tuple[str, ...]:
        """Deterministically ordered deduped blocking reason codes across all checks."""
        seen: dict[str, None] = {}
        for check in self.checks:
            if not check.satisfied:
                seen.setdefault(check.reason_code)
        return tuple(seen)

    def blocking_reasons_for(self, dependent_rev_id: str) -> tuple[str, ...]:
        """Return deduped blocking reason codes recorded for one dependent revision."""
        seen: dict[str, None] = {}
        for check in self.checks:
            if check.dependent_rev_id == dependent_rev_id and not check.satisfied:
                seen.setdefault(check.reason_code)
        return tuple(seen)

    def to_dict(self) -> dict[str, Any]:
        """Serialize gate report into JSON-compatible dictionary."""
        return {
            "config_hash": self.config_hash,
            "query_utc": self.query_utc,
            "issuable_rev_ids": list(self.issuable_rev_ids),
            "blocked_rev_ids": list(self.blocked_rev_ids),
            "blocking_reason_codes": list(self.blocking_reason_codes),
            "all_clear": self.all_clear,
            "checks": [c.to_dict() for c in self.checks],
        }
