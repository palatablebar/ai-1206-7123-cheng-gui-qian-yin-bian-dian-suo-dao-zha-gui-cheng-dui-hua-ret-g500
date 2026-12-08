"""Data contracts for SOP revision DAG cycle checking and UTC half-open windows."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


class RevisionCycleError(ValueError):
    """Raised when revision dependency graph contains a self-loop or directed cycle."""

    def __init__(self, cycle_path: tuple[str, ...]) -> None:
        self.cycle_path = cycle_path
        super().__init__(f"Cyclic revision dependency detected: {' -> '.join(cycle_path)}")


@dataclass(frozen=True)
class SopRevisionNode:
    """Versioned traction substation switching SOP revision node."""

    rev_id: str
    clause_id: str
    version_num: int
    title: str
    voltage_level: str
    equipment_code: str
    effective_start_utc: str
    effective_end_utc: str | None
    supersedes_rev_id: str | None
    requires_rev_ids: tuple[str, ...]
    status: str
    content: str

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SopRevisionNode":
        """Construct a SopRevisionNode from serialized revision data."""
        return cls(
            rev_id=str(data["rev_id"]),
            clause_id=str(data["clause_id"]),
            version_num=int(data["version_num"]),
            title=str(data["title"]),
            voltage_level=str(data["voltage_level"]),
            equipment_code=str(data.get("equipment_code", "")),
            effective_start_utc=str(data["effective_start_utc"]),
            effective_end_utc=(
                str(data["effective_end_utc"])
                if data.get("effective_end_utc") is not None
                else None
            ),
            supersedes_rev_id=(
                str(data["supersedes_rev_id"])
                if data.get("supersedes_rev_id") is not None
                else None
            ),
            requires_rev_ids=tuple(str(x) for x in (data.get("requires_rev_ids") or ())),
            status=str(data.get("status", "ACTIVE")).upper(),
            content=str(data["content"]),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize revision node."""
        return asdict(self)


@dataclass(frozen=True)
class OverlapConflict:
    """Represents two non-revoked revisions of the same clause with overlapping UTC windows."""

    clause_id: str
    rev_id_a: str
    rev_id_b: str
    overlap_start_utc: str
    overlap_end_utc: str | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize overlap conflict record."""
        return asdict(self)


@dataclass(frozen=True)
class ExcludedRevisionRecord:
    """Audit record explaining why a revision was pruned before retrieval."""

    rev_id: str
    clause_id: str
    reason_code: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize excluded revision record."""
        return asdict(self)


@dataclass(frozen=True)
class RevisionResolutionReport:
    """Output of revision DAG validation and half-open effective window pruning."""

    config_hash: str
    query_utc: str
    active_revisions: tuple[SopRevisionNode, ...]
    excluded_revisions: tuple[ExcludedRevisionRecord, ...]
    overlap_conflicts: tuple[OverlapConflict, ...] = field(default_factory=tuple)
    topological_order: tuple[str, ...] = field(default_factory=tuple)
    cache_hit: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize resolution report into JSON-compatible dictionary."""
        return {
            "config_hash": self.config_hash,
            "query_utc": self.query_utc,
            "active_rev_ids": [r.rev_id for r in self.active_revisions],
            "active_revisions": [r.to_dict() for r in self.active_revisions],
            "excluded_revisions": [e.to_dict() for e in self.excluded_revisions],
            "overlap_conflicts": [c.to_dict() for c in self.overlap_conflicts],
            "topological_order": list(self.topological_order),
            "cache_hit": self.cache_hit,
        }
